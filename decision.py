"""Voting and states. Pure logic: time and idle seconds are passed in, so it can be simulated.

  ACTIVE    you're typing                         camera off
  WATCHING  idle, looking for you                 camera on
  SETTLED   clearly there, short checks           camera mostly off
  CHECKING  a check didn't find you               camera on
  COUNTDOWN last chance                           camera on
  AWAY      a "would lock" was logged             camera off
  BLIND     can't tell for a while, retry later   camera mostly off
"""
from collections import deque
from enum import Enum


class Vote(str, Enum):
    HERE = "here"                # your track continues
    UNCONFIRMED = "unconfirmed"  # someone is there, maybe not you
    UNKNOWN = "unknown"          # can't tell
    GONE = "gone"                # clear view, nobody there
    OBJECT = "object"            # looks like a person but never moves, such as a jacket


SOMEONE = (Vote.HERE, Vote.UNCONFIRMED)
NOBODY = (Vote.GONE, Vote.OBJECT)


class Decider:
    def __init__(self, settings):
        self.s = settings
        self.pace = settings.looks_per_second  # what the hardware really manages, see hardware.py
        self.state = "ACTIVE"
        self.camera = "off"  # off, standby (process ready, camera closed) or on
        self.since = 0.0
        self.votes = deque()
        self._start_session(0.0)

    # ------------------------------------------------------------ helpers
    def _start_session(self, now):
        self.votes.clear()
        self.last_someone = None
        self.last_clear = now
        self.retry = self.s.blind_retry
        self.away_since = None
        self.check_votes = None  # looks of the running short check, None between checks
        self.next_check = 0.0
        self.check_started = 0.0

    def _go(self, state, now, camera, **details):
        event = {"event": "state", "from": self.state, "to": state, **details}
        self.state, self.since, self.camera = state, now, camera
        return event

    def _recent(self, now, seconds):
        return [v for t, v in self.votes if now - t <= seconds]

    def gone_evidence(self, now):
        """Share of 'gone' looks, or None if the window isn't properly filled."""
        votes = self._recent(now, self.s.window)
        first = next((t for t, _ in self.votes if now - t <= self.s.window), None)
        needed = 0.5 * self.s.window * self.pace
        if first is None or now - first < self.s.window - 2 or len(votes) < needed:
            return None
        return sum(v in NOBODY for v in votes) / len(votes)

    # ------------------------------------------------------------ inputs
    def stop(self, now, state):
        """Pause, Windows lock or wake from sleep: camera off and evidence dropped."""
        if self.state == state:
            return []
        event = self._go(state, now, "off")
        self._start_session(now)
        return [event]

    def look(self, now, vote):
        self.votes.append((now, vote))
        while self.votes and now - self.votes[0][0] > max(self.s.settled_after, self.s.window) + 5:
            self.votes.popleft()
        if vote in SOMEONE:
            self.last_someone = now
        if vote is not Vote.UNKNOWN:
            self.last_clear = now
        if self.check_votes is not None:
            self.check_votes.append(vote)

    def tick(self, now, idle):
        s, events = self.s, []

        if idle < s.idle_start:
            if self.state == "ACTIVE":
                return events
            if self.state == "AWAY":
                away = now - self.away_since
                events.append({"event": "returned", "after": round(away, 1),
                               "likely_false_alarm": away <= s.false_alarm_after})
            elif self.state == "COUNTDOWN":
                events.append({"event": "countdown_cancelled", "by": "input"})
            events.append(self._go("ACTIVE", now, "off"))
            self._start_session(now)
            return events

        if self.state in ("ACTIVE", "PAUSED", "LOCKED"):
            self._start_session(now)
            return [self._go("WATCHING", now, "on")]

        if self.state in ("WATCHING", "CHECKING"):
            return self._watching(now, idle)
        if self.state in ("SETTLED", "BLIND"):
            return self._short_checks(now)
        if self.state == "COUNTDOWN":
            return self._countdown(now)
        return events  # AWAY: wait for input

    # ------------------------------------------------------------ states
    def _watching(self, now, idle):
        s = self.s
        gone = self.gone_evidence(now)
        if gone is not None and gone >= s.gone_share and idle >= s.lock_idle:
            return [self._go("COUNTDOWN", now, "on", gone_share=round(gone, 2))]
        if now - max(self.last_clear, self.since) > s.blind_after:
            self.next_check = now + self.retry
            return [self._go("BLIND", now, "standby")]
        recent = self._recent(now, s.settled_after)
        enough = len(recent) >= 0.5 * s.settled_after * self.pace
        if self.state == "WATCHING" and now - self.since >= s.settled_after and enough \
                and sum(v in SOMEONE for v in recent) >= 0.8 * len(recent):
            self.next_check = now + s.settled_every
            return [self._go("SETTLED", now, "standby")]
        last = self._recent(now, max(3, 8 / self.pace))
        if self.state == "CHECKING" and len(last) >= 5 and sum(v in SOMEONE for v in last) >= 0.8 * len(last):
            return [self._go("WATCHING", now, "on")]
        return []

    def _short_checks(self, now):
        s = self.s
        if self.check_votes is None:
            if now >= self.next_check:
                self.check_votes, self.check_started, self.camera = [], now, "on"
            return []
        if len(self.check_votes) < s.settled_looks and now - self.check_started < 12:
            return []
        votes, self.check_votes = self.check_votes, None
        clear = [v for v in votes if v is not Vote.UNKNOWN]
        if any(v in SOMEONE for v in clear) and clear[-1] is not Vote.OBJECT:
            self.retry = s.blind_retry
            if self.state == "BLIND":
                return [self._go("WATCHING", now, "on")]
            self.next_check, self.camera = now + s.settled_every, "standby"
            return []
        if clear or self.state == "SETTLED":  # nobody there, or suddenly can't tell: look properly
            self.last_clear = now
            return [self._go("CHECKING", now, "on")]
        self.retry = min(self.retry * 2, s.blind_retry_max)
        self.next_check, self.camera = now + self.retry, "standby"
        return []

    def _countdown(self, now):
        votes = [v for t, v in self.votes if t >= self.since]
        if sum(v in SOMEONE for v in votes[-3:]) >= 2:
            self.votes.clear()  # old "gone" looks must not restart the countdown
            return [{"event": "countdown_cancelled", "by": "someone seen"}, self._go("CHECKING", now, "on")]
        if now - self.since < self.s.countdown:
            return []
        needed = 0.5 * self.s.countdown * self.pace
        if len(votes) < needed or sum(v in NOBODY for v in votes) < self.s.gone_share * len(votes):
            self.votes.clear()
            return [{"event": "countdown_cancelled", "by": "not sure any more"}, self._go("CHECKING", now, "on")]
        self.away_since = now
        unseen = None if self.last_someone is None else round(now - self.last_someone, 1)
        return [{"event": "would_lock", "gone_share": round(sum(v in NOBODY for v in votes) / len(votes), 2),
                 "object_left": Vote.OBJECT in votes,
                 "seconds_since_seen": unseen}, self._go("AWAY", now, "off")]
