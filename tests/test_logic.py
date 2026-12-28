"""Simulated days at the desk. No camera, NPU or Windows needed.

Run: python -m unittest discover -s tests
"""
import json
import random
import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from camera_choice import CameraChoice
from engine import Engine
from settings import Settings, load
from tracker import Tracker

LEGACY = Settings(samples="self-learning")
SEAT = (0.3, 0.2, 0.4, 0.8)


def face(seed):
    """A made-up embedding: the same seed gives similar, but not identical, vectors."""
    base, noise = random.Random(seed), random.Random()
    v = [base.gauss(0, 1) + noise.gauss(0, 0.35) for _ in range(64)]
    length = sum(x * x for x in v) ** 0.5
    return [x / length for x in v]


def person(box=SEAT, score=0.8, who=1, motion=9.0, moving=None):
    return box, score, face(who), motion, motion if moving is None else moving


def jacket(score=0.8, motion=1.0, box=SEAT):
    """motion can still be high just after you left, because it looks back; moving can't."""
    return person(box, score, who=9, motion=motion, moving=1.0)


class Desk:
    """Plays a scene: scene(t) returns a list of people, or a string for an unclear picture."""

    def __init__(self, scene, settings=None, pace=None, dark=False):
        self.s = settings or Settings()
        self.pace, self.dark = pace or self.s.looks_per_second, dark
        self.scene, self.events, self.votes = scene, [], []
        self.t, self.last_input, self.next_look, self.camera_time = 1000.0, 1000.0, 0.0, 0.0
        self.start = self.t
        self.engine = Engine(self.s, lambda e: self.events.append({"t": round(self.t - self.start, 1), **e}))
        self.engine.pace = self.pace

    def run(self, seconds, typing=False):
        for _ in range(int(seconds * 10)):
            self.t += 0.1
            if typing:
                self.last_input = self.t
            was_on = self.engine.camera == "on"
            self.engine.tick(self.t, self.t - self.last_input)
            if self.engine.camera != "on":
                continue
            self.camera_time += 0.1
            if not was_on:
                self.next_look = self.t + 2  # opening and warm-up
            if self.t >= self.next_look:
                self.next_look += 1 / self.pace
                view = self.scene(self.t - self.start)
                if view is None:
                    continue  # camera sends nothing
                if isinstance(view, str):
                    look = {"clear": False, "why": view}
                else:
                    look = {"clear": True, "dark": self.dark, "people": [(p[0], p[1]) for p in view], "embeddings": [p[2] for p in view],
                            "motion": [p[3] for p in view], "moving": [p[4] for p in view]}
                self.votes.append((round(self.t - self.start, 1), self.engine.look(self.t, look).value))
        return self

    def know(self, who=1):
        """As if "Learn me" was used before the scene."""
        assert self.engine.gallery.learn([face(who) for _ in range(20)])
        return self

    def named(self, name):
        return [e for e in self.events if e["event"] == name]


class WouldLock(unittest.TestCase):
    def test_leaving_right_after_typing(self):
        desk = Desk(lambda t: []).run(100)
        locks = desk.named("would_lock")
        self.assertEqual(len(locks), 1)
        self.assertGreaterEqual(locks[0]["t"], 60)
        self.assertLessEqual(locks[0]["t"], 90)
        self.assertEqual(desk.engine.camera, "off")

    def test_walking_out_sideways_is_seen(self):
        def scene(t):
            if t < 20:
                return [person()]
            x = 0.3 + (t - 20) * 0.25
            return [person((x, 0.1, min(0.4, 1 - x), 0.9))] if x < 0.95 else []
        desk = Desk(scene).run(120)
        self.assertEqual([e["exit"] for e in desk.named("would_lock")], ["edge"])

    def test_leaving_while_settled(self):
        for leave_at in (300, 305, 311, 317):
            desk = Desk(lambda t: [person()] if t < leave_at else []).run(leave_at + 95)
            locks = desk.named("would_lock")
            self.assertEqual(len(locks), 1, leave_at)
            self.assertLessEqual(locks[0]["t"] - leave_at, 90)


class NeverLock(unittest.TestCase):
    def assertNoLock(self, desk):
        self.assertEqual(desk.named("would_lock"), [])

    def test_reading_still_for_an_hour_uses_little_camera(self):
        desk = Desk(lambda t: [person()]).run(3600)
        self.assertNoLock(desk)
        self.assertEqual(desk.engine.state, "SETTLED")
        self.assertLess(desk.camera_time / 3600, 0.25)

    def test_leaning_back_with_weak_detections(self):
        desk = Desk(lambda t: [person()] if t < 20 else [person((0.32, 0.3, 0.36, 0.7), 0.57)]).run(300)
        self.assertNoLock(desk)

    def test_flickering_detector(self):
        rng = random.Random(3)
        desk = Desk(lambda t: [person()] if rng.random() < 0.4 else []).run(600)
        self.assertNoLock(desk)

    def test_dark_covered_or_silent_camera(self):
        for view in ("dark or covered", "frozen", None):
            desk = Desk(lambda t: view).run(1800)
            self.assertNoLock(desk)
            self.assertEqual(desk.engine.state, "BLIND")
            self.assertLess(desk.camera_time / 1800, 0.15)

    def test_camera_dies_in_the_countdown(self):
        desk = Desk(lambda t: [] if t < 61 else None).run(200)
        self.assertTrue(any(e.get("to") == "COUNTDOWN" for e in desk.events))
        self.assertNoLock(desk)

    def test_coming_back_in_the_countdown(self):
        desk = Desk(lambda t: [] if t < 63 else [person()]).run(200)
        self.assertEqual([e["by"] for e in desk.named("countdown_cancelled")], ["someone seen"])
        self.assertNoLock(desk)

    def test_colleague_in_the_chair_is_unconfirmed(self):
        desk = Desk(lambda t: [person()] if t < 20 else [] if t < 35 else [person(who=2)]).run(300)
        self.assertNoLock(desk)
        self.assertEqual({v for t, v in desk.votes if t > 40}, {"unconfirmed"})


class RecordedScores(unittest.TestCase):
    """Replays the scores measured on the real laptop (numbers only, no pictures)."""
    scenes = json.loads((Path(__file__).parent / "calibration_scores.json").read_text())

    def test_you_in_every_position_never_locks(self):
        for name, scene in self.scenes.items():
            if scene["there"]:
                rng = random.Random(1)
                desk = Desk(lambda t: [person(score=rng.choice(scene["scores"]))]).run(400)
                self.assertEqual(desk.named("would_lock"), [], name)
                self.assertEqual({v for t, v in desk.votes if t > 15}, {"here"}, name)

    def test_leaving_a_jacket_or_empty_chair_behind_locks(self):
        for name, scene in self.scenes.items():
            if not scene["there"]:
                rng = random.Random(1)
                desk = Desk(lambda t: [person()] if t < 40 else [person(score=rng.choice(scene["scores"]))]).run(130)
                locks = desk.named("would_lock")
                self.assertEqual(len(locks), 1, name)
                self.assertLessEqual(locks[0]["t"] - 40, 90, name)


class Jackets(unittest.TestCase):
    """A jacket that scores as high as a person, in the place where you sat."""

    def test_jacket_left_behind(self):
        for leave_at, limit in ((15, 90), (60, 90), (300, 120), (311, 120)):
            for score in (0.5, 0.58, 0.77, 0.9):
                # the movement history still contains you at first: 20 s, or two short checks once settled
                history = 20 if leave_at < 120 else 46
                desk = Desk(lambda t: [person()] if t < leave_at else
                            [jacket(score, 9.0 if t < leave_at + history else 1.0)]).know().run(leave_at + limit + 10)
                locks = desk.named("would_lock")
                self.assertEqual(len(locks), 1, (leave_at, score))
                self.assertLessEqual(locks[0]["t"] - leave_at, limit, (leave_at, score))
                self.assertEqual(locks[0]["object_left"], score >= 0.55)

    def test_you_next_to_a_jacket(self):
        desk = Desk(lambda t: [person(), jacket(0.85, box=(0.65, 0.3, 0.3, 0.7))]).run(400)
        self.assertEqual(desk.named("would_lock"), [])
        self.assertEqual({v for t, v in desk.votes if t > 15}, {"here"})

    def test_flickering_object_that_blocked_the_first_real_test(self):
        rng = random.Random(5)
        desk = Desk(lambda t: [jacket(rng.uniform(0.4, 0.65))])
        desk.know().run(100)
        self.assertEqual(len(desk.named("would_lock")), 1)

    def test_reading_motionless_for_minutes_is_still_you(self):
        for settings in (Settings(), TestMode.settings):
            desk = Desk(lambda t: [person(motion=0.7 if t > 25 else 9.0)], settings).know().run(600)
            self.assertEqual(desk.named("would_lock"), [])
            self.assertNotIn("SETTLED -> CHECKING", [f"{e.get('from')} -> {e.get('to')}" for e in desk.events])
            votes = [v for t, v in desk.votes if t > 15]
            self.assertLessEqual(set(votes), {"here", "unknown"})  # unknown: the first looks after going still
            self.assertEqual(votes[-1], "here")

    def test_motionless_with_nothing_to_compare_never_locks(self):
        desk = Desk(lambda t: [person(motion=0.7)]).run(600)
        self.assertEqual(desk.named("would_lock"), [])

    def test_jacket_that_looks_a_bit_like_you(self):
        """The real one of 2026-12-27: 0.45-0.55 look by look, which used to flip between two answers."""
        rng = random.Random(4)
        for low, high, locks in ((0.45, 0.55, 1), (0.65, 0.98, 0)):
            desk = Desk(lambda t: [jacket()], TestMode.settings).know()
            desk.engine.gallery.score = lambda e: rng.uniform(low, high)
            self.assertEqual(len(desk.run(120).named("would_lock")), locks)

    def test_jacket_is_never_learned_as_you(self):
        desk = Desk(lambda t: [person()] if t < 20 else [jacket(motion=9.0)], LEGACY).run(26).run(1, typing=True)
        self.assertGreaterEqual(len(desk.engine.gallery), 3)
        self.assertLess(desk.engine.gallery.score(face(9)), 0.5)


class FixedSamples(unittest.TestCase):
    def test_nothing_in_normal_use_changes_them(self):
        """You, a bumped jacket, other clothes and a stranger: the samples stay exactly the same."""
        for settings in (Settings(), TestMode.settings):
            desk = Desk(lambda t: self.scene(t), settings).know()
            before = list(desk.engine.gallery.samples)
            for scene in (lambda t: [person()], lambda t: [person(who=9, motion=9.0, moving=16.0)], lambda t: [person(who=5)],
                          lambda t: [jacket()]):
                self.scene = scene
                for _ in range(3):
                    desk.run(40).run(2, typing=True)
            self.assertEqual(desk.engine.gallery.samples, before)

    def test_bumping_the_chair(self):
        """2026-12-27 16:17: after one bump the jacket went from 46% to 98% like you."""
        for settings in (Settings(), TestMode.settings):
            start = settings.idle_start + 8
            desk = Desk(lambda t: [person(who=9, motion=9.0 if t < start + settings.still_window else 0.9,
                                          moving=16.0 if start <= t < start + 5 else 1.0)], settings).know().run(150)
            self.assertLess(desk.engine.gallery.score(face(9)), 0.5)
            self.assertEqual(len(desk.named("would_lock")), 1)

    def test_other_clothes_are_noticed_and_never_lock(self):
        desk = Desk(lambda t: self.scene(t)).know()
        self.scene = lambda t: [person(who=5)]
        for _ in range(3):
            desk.run(20).run(2, typing=True)
        self.assertEqual(len(desk.named("samples_do_not_fit")), 1)
        self.scene = lambda t: [person(who=5, motion=0.7)]
        self.assertEqual(desk.run(300).named("would_lock"), [])
        desk.run(2, typing=True)
        self.scene = lambda t: [person()]  # your usual clothes again
        desk.run(20).run(2, typing=True)
        self.assertEqual(len(desk.named("samples_fit")), 1)

    def test_nothing_learned_yet(self):
        desk = Desk(lambda t: [person()] if t < 20 else [jacket()]).run(300)
        self.assertEqual((desk.named("would_lock"), len(desk.engine.gallery)), ([], 0))


class LearnMe(unittest.TestCase):
    def learn(self, scene, seconds=70, **first):
        desk = Desk(scene)
        if first:
            desk.know(**first)
        desk.run(3, typing=True)
        desk.engine.start_learning(desk.t)
        return desk.run(seconds, typing=True)

    def test_learning_while_typing(self):
        desk = self.learn(lambda t: [person()])
        done = desk.named("learned")
        self.assertEqual([e["ok"] for e in done], [True])
        self.assertLess(done[0]["t"], 30)
        self.assertEqual((desk.engine.state, desk.engine.camera), ("ACTIVE", "off"))
        self.assertLess(desk.camera_time, 25)
        self.assertGreater(desk.engine.gallery.score(face(1)), 0.8)
        self.assertLess(desk.engine.gallery.score(face(9)), 0.5)

    def test_not_typing_meanwhile_is_fine(self):
        desk = Desk(lambda t: [person()]).run(30)
        desk.engine.start_learning(desk.t)
        desk.run(30)
        self.assertEqual([e["ok"] for e in desk.named("learned")], [True])

    def test_bad_attempts_keep_the_old_samples(self):
        same = person(who=5)
        for scene, why in ((lambda t: [], "clearly in view"), (lambda t: None, "no clear picture"), (lambda t: "dark", "no clear picture"),
                           (lambda t: [person(who=5), person((0, 0.3, 0.2, 0.6), who=2)], "more than one"), (lambda t: [same], "hardly moved")):
            desk = self.learn(scene, who=1)
            done = desk.named("learned")
            self.assertEqual([e["ok"] for e in done], [False])
            self.assertIn(why, done[0]["why"])
            self.assertGreater(desk.engine.gallery.score(face(1)), 0.8)
            self.assertEqual(desk.engine.camera, "off")

    def test_pause_interrupts_it(self):
        desk = self.learn(lambda t: [person()], seconds=5)
        desk.engine.stop(desk.t, "PAUSED")
        self.assertEqual((desk.named("learned")[0]["ok"], desk.engine.camera), (False, "off"))

    def test_changing_camera_starts_over(self):
        desk = Desk(lambda t: [person(who=1 if t < 12 else 6)])
        look = desk.engine.look
        desk.engine.look = lambda now, view: look(now, {**view, "camera": "colour" if now - 1000 < 12 else "infrared"})
        desk.engine.start_learning(desk.t)
        desk.run(50, typing=True)
        self.assertEqual([(e["ok"], e["camera"]) for e in desk.named("learned")], [(True, "infrared")])
        self.assertEqual(len(desk.engine.galleries["colour"]), 0)
        self.assertLess(desk.engine.galleries["infrared"].score(face(1)), 0.5)


class LegacyClothes(unittest.TestCase):
    """samples = "self-learning". who=1 is you, who=5 is you in other clothes (unlike before), who=9 is the jacket on the chair."""

    def used_to_you(self, settings=None):
        desk = Desk(lambda t: self.scene(t), replace(settings or Settings(), samples="self-learning"))
        self.scene = lambda t: [person()]
        for _ in range(3):
            desk.run(20).run(2, typing=True)
        return desk

    def test_pictures_of_hanging_up_a_jacket_are_set_aside(self):
        desk = self.used_to_you()
        likeness = lambda: sum(desk.engine.gallery.score(face(9)) for _ in range(20)) / 20  # one face is too noisy
        before = likeness()
        mixed = [[(a + b) / 2 ** 0.5 for a, b in zip(face(7), face(9))] for _ in range(4)]
        self.assertEqual(desk.engine.gallery.confirm(mixed), (0, 4))
        self.assertEqual(max(sum(x * y for x, y in zip(face(9), e)) for e in desk.engine.gallery.examples) < 0.5, True)
        desk.engine.gallery.confirm([face(1)])  # you're back to normal: forget them
        self.assertAlmostEqual(likeness(), before, delta=0.15)

    def test_new_clothes_then_reading_motionless(self):
        for settings in (Settings(), TestMode.settings):
            desk = self.used_to_you(settings)
            start = desk.t - desk.start
            self.scene = lambda t: [person(who=5, motion=9.0 if t < start + 30 else 0.7)]
            self.assertEqual(desk.run(400).named("would_lock"), [])

    def test_bumping_the_chair_does_not_turn_the_jacket_into_you(self):
        """2026-12-27 16:17: one bump looked like movement for 3 to 5 seconds, and the jacket went from 46% to 98%."""
        for settings in (Settings(), TestMode.settings):
            for bump in (3, 5):
                desk = self.used_to_you(settings)
                start = desk.t - desk.start + settings.idle_start + 8
                self.scene = lambda t: [person(who=9, motion=9.0 if t < start + settings.still_window else 0.9,
                                               moving=16.0 if start <= t < start + bump else 1.0)]
                desk.run(150)
                self.assertLess(desk.engine.gallery.score(face(9)), 0.5)
                self.assertEqual(len(desk.named("would_lock")), 1)

    def test_new_clothes_are_learned_after_three_times(self):
        desk = self.used_to_you()
        self.scene = lambda t: [person(who=5)]
        for _ in range(3):
            desk.run(20).run(2, typing=True)
        self.assertGreater(desk.engine.gallery.score(face(5)), 0.7)
        self.assertLess(desk.engine.gallery.score(face(1)), 0.5)


class Cameras(unittest.TestCase):
    def test_dark_switches_to_infrared_and_back_later(self):
        choice = CameraChoice("auto", 45)
        self.assertEqual(choice.pick(0), "colour")
        self.assertEqual([choice.too_dark(i, "colour", b) for i, b in enumerate((20, 20, 90, 20, 20, 20))], [False] * 5 + [True])
        self.assertEqual((choice.pick(6), choice.pick(604), choice.pick(606)), ("infrared", "infrared", "colour"))
        self.assertFalse(choice.too_dark(700, "infrared", 5))

    def test_broken_camera_uses_infrared_for_a_minute(self):
        choice = CameraChoice("auto", 45)
        self.assertTrue(choice.failed(0, "colour"))
        self.assertEqual((choice.pick(1), choice.pick(61)), ("infrared", "colour"))
        self.assertFalse(choice.failed(2, "infrared"))  # nothing left to fall back to

    def test_no_infrared_camera_stays_on_the_normal_one(self):
        choice = CameraChoice("auto", 45)
        self.assertTrue([choice.too_dark(i, "colour", 20) for i in range(3)][-1])
        self.assertTrue(choice.failed(3, "infrared"))
        self.assertEqual(choice.pick(3), "colour")
        self.assertFalse(any(choice.too_dark(t, "colour", 20) for t in range(4, 600)))
        self.assertTrue(any(choice.too_dark(t, "colour", 20) for t in range(604, 610)))  # looks again later

    def test_both_cameras_broken_is_an_error(self):
        choice = CameraChoice("auto", 45)
        self.assertTrue(choice.failed(0, "colour"))
        self.assertFalse(choice.failed(1, "infrared"))

    def test_dark_empty_picture_proves_nothing(self):
        for leave_at in (0, 30, 200):
            desk = Desk(lambda t: [person()] if t < leave_at else [], dark=True).run(600)
            self.assertEqual(desk.named("would_lock"), [])
        self.assertEqual(desk.engine.state, "BLIND")
        self.assertLess(desk.camera_time, 420)

    def test_someone_seen_in_the_dark_counts(self):
        desk = Desk(lambda t: [person()], dark=True).run(300)
        self.assertEqual({v for _, v in desk.votes[2:]}, {"here"})
        self.assertEqual(desk.engine.state, "SETTLED")

    def test_fixed_camera_never_switches(self):
        choice = CameraChoice("colour", 45)
        self.assertEqual([choice.too_dark(i, "colour", 1) for i in range(5)], [False] * 5)
        self.assertFalse(choice.failed(0, "colour"))
        with self.assertRaises(ValueError):
            CameraChoice("ir")

    def test_switching_while_you_sit_there(self):
        """The light goes off: other camera, other box, other-looking pictures. Still you, and learned separately."""
        kind = lambda t: "colour" if t < 60 else "infrared"
        desk = Desk(lambda t: [person()] if t < 60 else [person((0.1, 0.4, 0.4, 0.6), who=6, motion=9.0 if t < 80 else 0.7)], LEGACY)
        look = desk.engine.look
        desk.engine.look = lambda now, view: look(now, {**view, "camera": kind(desk.t - desk.start)})
        desk.run(50).run(1, typing=True)
        self.assertGreaterEqual(len(desk.engine.galleries["colour"]), 3)
        desk.run(300)
        self.assertEqual(desk.named("would_lock"), [])
        self.assertEqual(desk.votes[-1][1], "here")
        self.assertGreater(desk.engine.gallery.score(face(6)), 0.6)
        self.assertLess(desk.engine.galleries["colour"].score(face(6)), 0.5)


class SlowHardware(unittest.TestCase):
    """The same answers with fewer looks per second."""
    PACES = (3.0, 2.0, 1.5, 1.2, 1.0)

    def test_leaving(self):
        for pace in self.PACES:
            for leave_at in (0, 30, 300, 311):
                with self.subTest(pace=pace, leave_at=leave_at):
                    desk = Desk(lambda t: [person()] if t < leave_at else [], pace=pace).run(leave_at + 100)
                    locks = desk.named("would_lock")
                    self.assertEqual(len(locks), 1)
                    self.assertLessEqual(locks[0]["t"] - leave_at, 95)

    def test_jacket_left_behind(self):
        for pace in self.PACES:
            with self.subTest(pace=pace):
                desk = Desk(lambda t: [person()] if t < 30 else [jacket(motion=9.0 if t < 50 else 1.0)], pace=pace).know().run(200)
                self.assertEqual(len(desk.named("would_lock")), 1)

    def test_staying(self):
        scenes = {"moving": lambda t: [person()], "motionless": lambda t: [person(motion=9.0 if t < 25 else 0.7)],
                  "missed for 6 seconds": lambda t: [] if 200 < t < 206 else [person()]}
        for pace in self.PACES:
            for name, scene in scenes.items():
                with self.subTest(pace=pace, scene=name):
                    desk = Desk(scene, pace=pace).know().run(900)
                    self.assertEqual(desk.named("would_lock"), [])
                    self.assertEqual(desk.engine.state, "SETTLED")
                    self.assertLess(desk.camera_time, 500)

    def test_much_slower_than_expected_never_locks_by_mistake(self):
        desk = Desk(lambda t: [person()], pace=0.3)
        desk.engine.pace = 1.0
        self.assertEqual(desk.run(600).named("would_lock"), [])

    def test_learning(self):
        for pace in self.PACES:
            with self.subTest(pace=pace):
                desk = Desk(lambda t: [person()], pace=pace)
                desk.engine.start_learning(desk.t)
                desk.run(40, typing=True)
                self.assertEqual([e["ok"] for e in desk.named("learned")], [True])


class TestMode(unittest.TestCase):
    """The short timers in config-test.toml must still give the right answers."""
    settings = load(Path(__file__).resolve().parents[1] / "config-test.toml")

    def test_leaving(self):
        for leave_at in (0, 15, 70, 77):
            for with_jacket in (False, True):
                history = 10 if leave_at < 30 else 26  # until the movement window no longer contains you
                desk = Desk(lambda t: [person()] if t < leave_at else
                            [jacket(motion=9.0 if t < leave_at + history else 1.0)] if with_jacket else [], self.settings)
                desk.know().run(leave_at + 75)
                locks = desk.named("would_lock")
                self.assertEqual(len(locks), 1, (leave_at, with_jacket))
                self.slowest = max(getattr(self, "slowest", 0), locks[0]["t"] - leave_at)
        self.assertLess(self.slowest, 65)

    def test_staying(self):
        self.assertEqual(Desk(lambda t: [person()], self.settings).run(300).named("would_lock"), [])
        rng = random.Random(2)
        desk = Desk(lambda t: [person(score=rng.uniform(0.5, 0.9))], self.settings).run(300)
        self.assertEqual(desk.named("would_lock"), [])


class Bookkeeping(unittest.TestCase):
    def test_typing_keeps_camera_off(self):
        desk = Desk(lambda t: [person()]).run(600, typing=True)
        self.assertEqual((desk.camera_time, desk.events), (0.0, []))

    def test_quick_return_is_flagged(self):
        desk = Desk(lambda t: []).run(75)
        self.assertEqual(desk.engine.state, "AWAY")
        desk.run(1, typing=True)
        self.assertTrue(desk.named("returned")[0]["likely_false_alarm"])
        desk.run(200)
        desk.run(1, typing=True)
        self.assertFalse(desk.named("returned")[1]["likely_false_alarm"])

    def test_pause_and_windows_lock_turn_the_camera_off(self):
        for state in ("PAUSED", "LOCKED"):
            desk = Desk(lambda t: [person()]).run(30)
            self.assertEqual(desk.engine.camera, "on")
            desk.engine.stop(desk.t, state)
            self.assertEqual((desk.engine.camera, desk.engine.state), ("off", state))

    def test_gallery_learns_you_and_separates_others(self):
        desk = Desk(lambda t: [person()], LEGACY)
        for _ in range(3):
            desk.run(25).run(2, typing=True)
        self.assertGreaterEqual(len(desk.engine.gallery), 3)
        self.assertLessEqual(len(desk.engine.gallery), 20)
        self.assertGreater(desk.engine.gallery.score(face(1)), desk.engine.gallery.score(face(2)) + 0.3)

    def test_gallery_does_not_learn_a_stranger(self):
        desk = Desk(lambda t: [person()] if t < 20 else [] if t < 35 else [person(who=2)], LEGACY).run(50).run(1, typing=True)
        self.assertEqual(len(desk.engine.gallery), 0)

    def test_retrieval_never_changes_a_vote(self):
        scene = lambda t: [person()] if t < 60 else [] if t < 75 else [person(who=1)]
        plain, trained = Desk(scene), Desk(scene)
        trained.know()
        self.assertEqual(plain.run(150).votes, trained.run(150).votes)

    def test_config_file_matches_defaults(self):
        self.assertEqual(load(), Settings())


class Tracking(unittest.TestCase):
    def test_two_people_keep_their_ids(self):
        tracker = Tracker(Settings())
        for i in range(30):
            a, b = (0.05 + i * 0.002, 0.2, 0.3, 0.8), (0.6 - i * 0.002, 0.3, 0.3, 0.7)
            tracker.update(i / 3, [(a, 0.8), (b, 0.8)] if i % 2 else [(b, 0.8), (a, 0.8)])
        self.assertEqual(sorted(t.id for t in tracker.tracks), [1, 2])
        self.assertLess(tracker.get(1).box[0] if tracker.get(1).hits else 1, 1)

    def test_weak_detection_continues_but_never_starts_a_track(self):
        tracker = Tracker(Settings())
        tracker.update(0, [(SEAT, 0.57)])
        self.assertEqual(tracker.tracks, [])
        tracker.update(1, [(SEAT, 0.8)])
        matched, _ = tracker.update(1.3, [(SEAT, 0.57)])
        self.assertEqual(list(matched), [1])


if __name__ == "__main__":
    unittest.main()
