"""Turns camera looks into votes: tracker + gallery + decider. No Windows calls in here."""
from collections import Counter, deque

from decision import Decider, Vote
from identity import new_gallery
from tracker import Tracker, iou


class Engine:
    LEARN_SECONDS, LEARN_TIMEOUT = 20, 60  # "Learn me": this long with pictures; give up after this long in all

    def __init__(self, settings, log):
        self.s = settings
        self.log = log  # function(dict)
        self.tracker = Tracker(settings)
        # Colour and infrared pictures of you don't compare well, so each camera has its own examples.
        self.galleries = {kind: new_gallery(settings) for kind in ("colour", "infrared")}
        self.camera_kind = "infrared"
        self.decider = Decider(settings)
        self.learning = None  # while "Learn me" runs: when it started, first picture, looks, embeddings
        self._new_session(0.0)
        self._summary_reset(0.0)

    @property
    def gallery(self):
        return self.galleries[self.camera_kind]

    @property
    def state(self):
        return self.decider.state

    @property
    def camera(self):
        return "on" if self.learning else self.decider.camera

    @property
    def pace(self):
        return self.decider.pace

    @pace.setter
    def pace(self, looks_per_second):
        self.decider.pace = looks_per_second

    def _new_session(self, now):
        self.tracker.reset()
        self.owner = None          # track id taken to be you
        self.owner_seen = None     # time of the last look that contained it
        self.owner_exit = None     # 'edge' or 'vanished' once it is lost
        self.owner_embeddings = deque(maxlen=8)  # (time, embedding), only while really moving
        for gallery in self.galleries.values():
            gallery.new_session()
        self.motionless = deque(maxlen=60)  # (time, box, likeness) of motionless detections
        self.empty_looks = 0       # clear looks with nobody, in a row
        self.owner_allowed = True  # no owner may be picked after the desk was seen empty
        self.session_start = now

    # ------------------------------------------------------------ clock
    def tick(self, now, idle):
        if self.learning:
            idle = 0  # you just asked for it, so you're there
            self._finish_learning(now)
        before = self.state
        events = self.decider.tick(now, idle)
        if before != "ACTIVE" and self.state == "ACTIVE":
            self._came_back(now)
        for event in events:
            if event["event"] == "would_lock":
                event["exit"] = self.owner_exit
            self.log(event)
        if before in ("ACTIVE", "PAUSED", "LOCKED") and self.state == "WATCHING":
            self._new_session(now)
        if self.camera == "off" or now - self.summary_start >= 60:
            self._summary_flush(now)

    def stop(self, now, state):
        if self.learning:
            self._learned(False, "it was interrupted")
        for event in self.decider.stop(now, state):
            self.log(event)
        self._new_session(now)
        self._summary_flush(now)

    def _came_back(self, now):
        """Input came back: the person tracked in the last 3 seconds was you."""
        if self.owner_seen is None or now - self.owner_seen > 3:
            return
        event = self.gallery.came_back([e for t, e in self.owner_embeddings if now - t <= 10])
        if event:
            self.log({**event, "camera": self.camera_kind})

    # ------------------------------------------------------------ "Learn me"
    def start_learning(self, now):
        self.learning = {"started": now, "first": None, "looks": 0, "crowded": 0, "embeddings": []}
        self.log({"event": "learning"})

    def _learning_look(self, now, look):
        progress = self.learning
        look["likeness"] = [None] * len(look.get("people", []))
        if not look["clear"]:
            return Vote.UNKNOWN
        progress["first"] = progress["first"] or now
        progress["looks"] += 1
        found = [i for i, (_, score) in enumerate(look["people"]) if score >= self.s.high_score]
        progress["crowded"] += len(found) > 1
        if len(found) != 1 or look["embeddings"][found[0]] is None:
            return Vote.UNKNOWN
        progress["embeddings"].append(look["embeddings"][found[0]])
        return Vote.HERE

    def _finish_learning(self, now):
        progress = self.learning
        if progress["first"] is None or now - progress["first"] < self.LEARN_SECONDS:
            if now - progress["started"] > self.LEARN_TIMEOUT:
                self._learned(False, "the camera gave no clear picture")
            return
        if progress["crowded"] > 0.2 * progress["looks"]:
            self._learned(False, "more than one person was in view")
        elif len(progress["embeddings"]) < 0.5 * self.LEARN_SECONDS * self.pace:
            self._learned(False, "you weren't clearly in view")
        elif not self.gallery.learn(progress["embeddings"]):
            self._learned(False, "you hardly moved, so all pictures look the same")
        else:
            self._learned(True)

    def _learned(self, ok, why=None):
        self.learning = None
        self.log({"event": "learned", "ok": ok, "why": why, "samples": len(self.gallery), "camera": self.camera_kind})

    # ------------------------------------------------------------ looks
    def _camera_changed(self, now, kind):
        """The other camera sees you in a different place, so tracks can't continue."""
        self.camera_kind = kind
        owner_allowed = self.owner_allowed
        self._new_session(now)
        self.owner_allowed = owner_allowed
        if self.learning:  # pictures of the two cameras can't be mixed
            self.learning.update(first=None, looks=0, crowded=0, embeddings=[])

    def look(self, now, look):
        if look.get("camera", self.camera_kind) != self.camera_kind:
            self._camera_changed(now, look["camera"])
        if self.learning:
            return self._learning_look(now, look)
        vote = self._vote(now, look)
        self.decider.look(now, vote)
        self.counts[vote.value] += 1
        self.top_scores.append(max((d[1] for d in look.get("people", [])), default=0.0))
        return vote

    def _vote(self, now, look):
        if not look["clear"]:
            self.problems[look.get("why", "unclear")] += 1
            return Vote.UNKNOWN
        people = [(tuple(box), score) for box, score in look["people"]]
        embeddings = look.get("embeddings") or [None] * len(people)
        motion = look.get("motion") or [None] * len(people)
        moving = look.get("moving") or [None] * len(people)
        look["likeness"] = [None if e is None else self.gallery.score(e) for e in embeddings]
        for i, (box, _) in enumerate(people):
            if motion[i] is not None and motion[i] < self.s.still_motion and look["likeness"][i] is not None:
                look["likeness"][i] = self._average_likeness(now, box, look["likeness"][i])
        kinds = [self._kind(*x) for x in zip(motion, look["likeness"])]
        objects = any(k == "object" and p[1] >= self.s.low_score for k, p in zip(kinds, people))
        unsure = any(k == "unsure" and p[1] >= self.s.low_score for k, p in zip(kinds, people))
        embeddings, moving = ([v for v, k in zip(values, kinds) if k == "person"] for values in (embeddings, moving))
        people = [p for p, k in zip(people, kinds) if k == "person"]
        matched, leftover = self.tracker.update(now, people)
        seen = [t for t in self.tracker.tracks if t.id in matched]
        self._pick_owner(now, seen)

        for track in seen:
            embedding = embeddings[matched[track.id]]
            if embedding is None or track.score < self.s.high_score:
                continue
            similarity = self.gallery.score(embedding)
            if similarity is not None:
                self.similarity["you" if track.id == self.owner else "other"].append(similarity)
            # Only someone moving right now is certainly not a jacket that was left in your place.
            i = matched[track.id]
            if track.id == self.owner and moving[i] is not None and moving[i] >= self.s.still_motion:
                self.owner_embeddings.append((now, embedding))
                self.gallery.saw_moving(embedding, now)

        if self.owner in matched:
            self.owner_seen, self.owner_exit, self.empty_looks = now, None, 0
            return Vote.HERE
        if self.owner is not None and self.owner_exit is None:  # just lost
            track = self.tracker.get(self.owner)
            self.owner_exit = track.exit_kind() if track else "vanished"
            self.log({"event": "track_lost", "how": self.owner_exit})
        if any(t.confirmed for t in seen):
            self.empty_looks = 0
            return Vote.UNCONFIRMED
        if seen or any(people[i][1] >= self.s.weak_score for i in leftover):
            return Vote.UNKNOWN
        if unsure or look.get("dark"):  # in the dark the detector can miss someone, so an empty picture proves nothing
            return Vote.UNKNOWN
        if objects:  # not counted as empty: if it was you sitting very still, your track must survive
            return Vote.OBJECT
        self.empty_looks += 1
        if self.empty_looks >= max(4, self.s.empty_drop * self.pace / self.s.looks_per_second):  # really empty: whoever comes next is a new person
            self.owner_allowed = False
            self.tracker.reset()
        if self.owner_exit == "vanished" and now - self.owner_seen < self.s.vanish_grace:
            return Vote.UNKNOWN
        return Vote.GONE

    def _average_likeness(self, now, box, likeness):
        """Single looks at the same jacket vary by 0.1, the mean over 3 seconds by 0.03. None with too few looks."""
        self.motionless.append((now, box, likeness))
        same = [k for t, b, k in self.motionless if now - t <= max(3, 5 / self.pace) and iou(b, box) >= 0.3]
        return sum(same) / len(same) if len(same) >= 3 else None

    def _kind(self, motion, likeness):
        """'person', 'object' or 'unsure' for one detection."""
        if motion is None or motion >= self.s.still_motion:
            return "person"
        if likeness is None:  # motionless, but nothing to compare it with
            return "unsure"
        if likeness >= self.s.looks_like_you:
            return "person"
        return "object" if likeness < self.s.looks_different and self.gallery.trusted else "unsure"

    def _pick_owner(self, now, seen):
        candidates = [t for t in seen if t.confirmed]
        if not candidates:
            return
        if self.owner is None:
            if self.owner_allowed and now - self.session_start <= self.s.owner_window:
                self.owner = max(candidates, key=lambda t: t.area).id
        elif all(t.id != self.owner for t in seen) and self.owner_exit != "edge" \
                and self.owner_allowed and now - self.owner_seen <= 3 and len(candidates) == 1:
            self.owner = candidates[0].id  # same person, but the box jumped (stood up, leaned in)

    # ------------------------------------------------------------ minute summaries
    def _summary_reset(self, now):
        self.summary_start = now
        self.counts, self.problems, self.top_scores = Counter(), Counter(), []
        self.similarity = {"you": [], "other": []}

    def _summary_flush(self, now):
        if self.counts:
            event = {"event": "looks", "votes": dict(self.counts),
                     "mean_top_score": round(sum(self.top_scores) / len(self.top_scores), 2)}
            if self.problems:
                event["problems"] = dict(self.problems)
            for who, values in self.similarity.items():
                if values:
                    event[f"match_{who}"] = {"n": len(values), "min": round(min(values), 3),
                                             "mean": round(sum(values) / len(values), 3), "max": round(max(values), 3)}
            self.log(event)
        self._summary_reset(now)
