"""Movement measured on made-up pictures with realistic noise."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from motion import Motion

BOX = (0.3, 0.2, 0.4, 0.8)


def play(times, shift=lambda t: 0, gain=lambda t: 1.0, noise=2.0):
    rng = np.random.default_rng(0)
    scene = np.kron(rng.uniform(20, 60, (18, 32)), np.ones((20, 20)))
    body = np.kron(rng.uniform(40, 140, (15, 13)), np.ones((20, 20)))
    motion = Motion()
    for t in times:
        picture = scene.copy()
        x = 192 + int(shift(t))
        picture[60:360, x:x + 260] = body
        motion.add(t, np.clip(picture * gain(t) + rng.normal(0, noise, picture.shape), 0, 255).astype(np.uint8))
    return motion


class MotionTest(unittest.TestCase):
    looks = np.arange(0, 30, 1 / 3)
    checks = np.concatenate([start + np.arange(4) / 3 for start in (0, 23, 46, 69)])

    def test_jacket_is_still_and_a_small_sway_is_not(self):
        self.assertLess(play(self.looks).of(BOX), 1.5)
        self.assertGreater(play(self.looks, shift=lambda t: 6 * np.sin(t / 2)).of(BOX), 2.5)

    def test_exposure_changes_are_not_movement(self):
        self.assertLess(play(self.looks, gain=lambda t: 1 + 0.3 * np.sin(t / 5)).of(BOX), 2.0)

    def test_works_across_short_checks(self):
        self.assertLess(play(self.checks).of(BOX), 1.5)
        self.assertGreater(play(self.checks, shift=lambda t: 8 * (int(t / 23) % 2)).of(BOX), 2.5)

    def test_no_answer_without_enough_history(self):
        self.assertIsNone(play(np.arange(0, 15, 1 / 3)).of(BOX))
        self.assertLessEqual(len(play(np.arange(0, 200, 1 / 3)).looks), 66)


if __name__ == "__main__":
    unittest.main()
