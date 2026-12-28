"""ByteTrack-style tracker for the one or two people a laptop camera sees.

The idea taken from ByteTrack: match clear detections to tracks first, then use the
low-confidence leftovers to keep existing tracks alive (leaning back, half out of frame).
Boxes are (x, y, w, h) as fractions of the frame.
"""
from dataclasses import dataclass


@dataclass
class Track:
    id: int
    box: tuple
    score: float
    first_seen: float
    last_seen: float
    vx: float = 0.0
    vy: float = 0.0
    hits: int = 1

    @property
    def confirmed(self):
        return self.hits >= 2

    @property
    def area(self):
        return self.box[2] * self.box[3]

    def predicted(self, now):
        dt = now - self.last_seen
        if dt > 1.0:  # after a gap, the last position is a better guess than old motion
            return self.box
        x, y, w, h = self.box
        return x + self.vx * dt, y + self.vy * dt, w, h

    def move_to(self, box, score, now):
        dt = now - self.last_seen
        if 0 < dt <= 1.0:
            dx = (box[0] + box[2] / 2) - (self.box[0] + self.box[2] / 2)
            dy = (box[1] + box[3] / 2) - (self.box[1] + self.box[3] / 2)
            self.vx = 0.5 * self.vx + 0.5 * dx / dt
            self.vy = 0.5 * self.vy + 0.5 * dy / dt
        else:
            self.vx = self.vy = 0.0
        self.box, self.score, self.last_seen = box, score, now
        self.hits += 1

    def exit_kind(self):
        """How this track ended: 'edge' (walked out sideways) or 'vanished'."""
        x, _, w, _ = self.box
        centre, left, right = x + w / 2, x <= 0.02, x + w >= 0.98
        if centre < 0.2 or centre > 0.8:
            return "edge"
        if left and not right and self.vx < -0.05:
            return "edge"
        if right and not left and self.vx > 0.05:
            return "edge"
        return "vanished"


def iou(a, b):
    ix = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    iy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    return inter / (a[2] * a[3] + b[2] * b[3] - inter)


class Tracker:
    def __init__(self, settings):
        self.s = settings
        self.tracks = []
        self._next_id = 1

    def reset(self):
        self.tracks = []

    def update(self, now, detections):
        """detections: [(box, score)]. Returns ({track_id: detection index}, unmatched indexes)."""
        self.tracks = [t for t in self.tracks if now - t.last_seen <= self.s.max_lost]
        high = [i for i, d in enumerate(detections) if d[1] >= self.s.high_score]
        low = [i for i, d in enumerate(detections) if self.s.low_score <= d[1] < self.s.high_score]
        matched = {}
        for candidates in (high, low):
            open_tracks = [t for t in self.tracks if t.id not in matched]
            pairs = sorted(((iou(t.predicted(now), detections[i][0]), t.id, i) for t in open_tracks for i in candidates),
                           reverse=True)
            used = set(matched.values())
            for overlap, track_id, i in pairs:
                if overlap < self.s.min_iou:
                    break
                if track_id not in matched and i not in used:
                    matched[track_id] = i
                    used.add(i)
        for track in self.tracks:
            if track.id in matched:
                track.move_to(*detections[matched[track.id]], now)
        used = set(matched.values())
        for i in high:  # only a clear detection may start a new track
            if i not in used:
                box, score = detections[i]
                self.tracks.append(Track(self._next_id, box, score, now, now))
                matched[self._next_id] = i
                used.add(i)
                self._next_id += 1
        return matched, [i for i in range(len(detections)) if i not in used]

    def get(self, track_id):
        return next((t for t in self.tracks if t.id == track_id), None)
