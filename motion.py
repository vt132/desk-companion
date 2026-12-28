"""How much something in the picture moves. A jacket never moves; a person can also sit still for a while,
so engine.py combines this with what the person looks like.

Each look is shrunk to 32x18 blocks, which averages away the sensor noise. Movement is how much
the blocks inside a box varied over the last 20 seconds, in percent of their brightness.
Measured on 2026-12-27: jacket 0.3-0.7%, someone reading 0.6% (motionless) to 40%, still background 1%.
"""
from collections import deque

import cv2
import numpy as np


class Motion:
    MAX_AGE, MIN_LOOKS = 90.0, 8
    COLUMNS, ROWS = 32, 18

    def __init__(self, window=20.0):
        self.window = window
        self.looks = deque()

    def add(self, now, grey):
        blocks = cv2.resize(grey.astype(np.float32), (self.COLUMNS, self.ROWS), interpolation=cv2.INTER_AREA)
        self.looks.append((now, blocks))
        # Keep the 4 newest looks older than the window: one whole short check to compare the next one with.
        while len(self.looks) > 4 and now - self.looks[4][0] >= self.window:
            self.looks.popleft()
        while now - self.looks[0][0] > self.MAX_AGE:
            self.looks.popleft()
        self._variation = {}

    def variation(self, seconds=None):
        """Per-block variation in percent, or None without enough history. seconds: only the newest looks."""
        looks = self.looks if seconds is None else [k for k in self.looks if self.looks[-1][0] - k[0] <= seconds]
        if seconds is None and (len(looks) < self.MIN_LOOKS or looks[-1][0] - looks[0][0] < 0.95 * self.window):
            return None
        if len(looks) < 4:
            return None
        if seconds not in self._variation:
            stack = np.stack([b for _, b in looks]) + 5
            reference = np.median(stack, 0)
            stack /= np.median(stack / reference, axis=(1, 2), keepdims=True)  # cancel exposure changes
            self._variation[seconds] = 100 * stack.std(0) / stack.mean(0)
        return self._variation[seconds]

    def of(self, box, seconds=None):
        variation = self.variation(seconds)
        if variation is None:
            return None
        x, y, w, h = box
        columns = (np.arange(self.COLUMNS) + 0.5) / self.COLUMNS
        rows = (np.arange(self.ROWS) + 0.5) / self.ROWS
        inside = variation[np.ix_((rows > y) & (rows < y + h), (columns > x) & (columns < x + w))]
        return round(float(np.percentile(inside, 90)), 2) if inside.size else None
