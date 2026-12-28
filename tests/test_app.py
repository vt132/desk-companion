"""Process supervision, logs and report, using a fake camera process."""
import json
import os
import sys
import tempfile
import time
import unittest
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import app
import debug_video
import report
from settings import Settings
from worker import Worker


class FastWorker(Worker):
    START_LIMIT, SILENT_LIMIT, CLOSE_LIMIT, LINGER = 3, 1, 1, 0.5


class Supervision(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.events = []

    def tearDown(self):
        self.worker.kill()
        self.folder.cleanup()

    def begin(self, mode):
        self.worker = FastWorker([sys.executable, str(HERE / "fake_watcher.py"), mode], self.events.append,
                                 Path(self.folder.name) / "errors.log")

    def drive(self, mode, until, limit=8):
        looks, end = [], time.monotonic() + limit
        while time.monotonic() < end:
            looks += self.worker.update(time.monotonic(), mode)
            if until(looks):
                return looks
            time.sleep(0.02)
        self.fail(f"not reached in {limit} s; events: {self.events}")

    def problems(self):
        return [e["why"] for e in self.events if e["event"] == "camera_problem"]

    def test_normal_life(self):
        self.begin("ok")
        self.drive("on", lambda looks: len(looks) >= 5)
        self.assertTrue(self.worker.camera_on)
        self.drive("standby", lambda _: not self.worker.camera_on)
        self.assertIsNotNone(self.worker.process)
        self.drive("on", lambda looks: len(looks) >= 2)
        self.drive("off", lambda _: self.worker.process is None)
        self.assertEqual(self.problems(), [])
        self.assertEqual(sum(e["event"] == "camera" for e in self.events), 2)

    def test_hang_is_killed_and_retried(self):
        self.begin("hang")
        self.drive("on", lambda _: self.problems())
        self.assertIn("stopped answering", self.problems()[0])
        self.assertEqual((self.worker.process, self.worker.camera_on), (None, False))
        self.drive("on", lambda _: self.worker.process is not None)

    def test_other_failures(self):
        for mode, words in (("error", "camera in use"), ("crash", "ended by itself"), ("never_ready", "did not start")):
            self.events.clear()
            self.begin(mode)
            self.drive("on", lambda _: self.problems())
            self.assertIn(words, self.problems()[0])
            self.assertIsNone(self.worker.process)

    def test_camera_that_will_not_close_is_killed(self):
        self.begin("wont_close")
        self.drive("on", lambda looks: looks)
        self.drive("standby", lambda _: self.problems())
        self.assertIn("did not close", self.problems()[0])
        self.assertIsNone(self.worker.process)

    def test_driver_that_crashes_is_left_out(self):
        self.begin("bad_driver")
        self.drive("on", lambda looks: looks)
        self.assertEqual((self.worker.skip, self.worker.hardware["device"], self.worker.hardware["pace"]), (["NPU"], "CPU", 2.0))
        self.assertIsNone(self.worker.problem)

    def test_driver_that_crashes_while_running_is_left_out_after_three_times(self):
        self.begin("dies_later")
        end = time.monotonic() + 12
        while time.monotonic() < end and not self.worker.skip:
            self.worker.retry_at = 0  # don't wait between attempts
            self.worker.update(time.monotonic(), "on")
            time.sleep(0.02)
        self.assertEqual((self.worker.skip, len(self.problems())), (["NPU"], 3))
        self.worker.retry_at = 0
        self.drive("on", lambda looks: looks)

    def test_when_nothing_works_it_says_so_and_starts_from_the_top(self):
        self.begin("nothing_works")
        self.worker.skip = ["NPU"]
        self.drive("on", lambda _: self.problems())
        self.assertIn("nothing here can run", self.worker.problem)
        self.assertEqual(self.worker.skip, [])

    def test_retries_slow_down(self):
        self.begin("ok")
        for _ in range(7):
            self.worker._fail(0, "test")
        self.assertEqual([e["retry_in"] for e in self.events], [2, 5, 15, 60, 300, 300, 300])


class Debug(unittest.TestCase):
    def test_delete_only_touches_recordings(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for name in ("2020-01-01_120000", "2020-01-01 my notes", "keep"):
                (root / name).mkdir()
            new = app.DebugRecording(root, 30)
            self.assertEqual(app.DebugRecording.delete(root, 3), 1)
            self.assertEqual(sorted(p.name for p in root.iterdir()), sorted(["2020-01-01 my notes", "keep", new.folder.name]))
            self.assertEqual(app.DebugRecording.delete(root), 1)
            self.assertFalse(new.folder.exists())

    def test_timeline_groups_votes(self):
        look = {"time": "2026-12-27T15:00:00.000", "event": "look", "people": [[0, 0, 1, 1, 0.7, 1.2]]}
        text = debug_video.timeline([{"time": "2026-12-27T14:59:59.000", "event": "step", "name": "Leaving"},
                                     {**look, "vote": "object"}, {**look, "vote": "object"}, {**look, "vote": "here"}])
        self.assertIn("STEP: Leaving", text)
        self.assertIn("object      x2", text)
        self.assertIn("movement 1.2-1.2%", text)


class Autostart(unittest.TestCase):
    def test_switch_on_and_off(self):
        real, app.RUN_NAME = app.RUN_NAME, "DeskCompanionSelfTest"  # leaves the real entry alone
        try:
            self.assertFalse(app.autostart_enabled())
            app.set_autostart(True)
            self.assertTrue(app.autostart_enabled())
            app.set_autostart(False)
            app.set_autostart(False)
            self.assertFalse(app.autostart_enabled())
        finally:
            app.set_autostart(False)
            app.RUN_NAME = real


class Files(unittest.TestCase):
    def test_old_logs_are_removed_and_other_files_kept(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            old = folder / f"events-{date.today() - timedelta(days=31)}.jsonl"
            recent = folder / f"events-{date.today() - timedelta(days=29)}.jsonl"
            other = folder / "events-notes.jsonl"
            for path in (old, recent, other, folder / "report.txt"):
                path.write_text("")
            app.clean(folder, Settings())
            self.assertEqual([p.exists() for p in (old, recent, other, folder / "report.txt")], [False, True, True, True])
            os.utime(folder / "report.txt", (0, 0))
            app.clean(folder, Settings())
            self.assertFalse((folder / "report.txt").exists())

    def test_both_modes_are_cleaned_whichever_runs(self):
        for mode in ("", "test"):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                old = [root / part / "debug" / "2020-01-01_120000" for part in ("", "test")]
                new = [root / part / "debug" / f"{datetime.now():%Y-%m-%d_%H%M%S}" for part in ("", "test")]
                for path in old + new:
                    path.mkdir(parents=True)
                app.clean(root / mode, Settings(), root)
                self.assertEqual([p.exists() for p in old + new], [False, False, True, True])

    def test_another_folder_leaves_the_usual_ones_alone(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / "data"
            old = root / "debug" / "2020-01-01_120000"
            old.mkdir(parents=True)
            app.clean(Path(folder) / "elsewhere", Settings(), root)
            self.assertTrue(old.exists())

    def test_logs_are_only_saved_in_test_mode(self):
        for test, expected in ((False, []), (True, [f"events-{date.today()}.jsonl"])):
            with tempfile.TemporaryDirectory() as folder:
                companion = app.Companion(Path(folder), test=test)
                companion.record({"event": "started"})
                self.assertEqual([p.name for p in Path(folder).iterdir()], expected)
                shown = [i.text for i in companion.icon.menu.items if i.visible]
                for name in ("That was wrong", "It missed me leaving", "Today's report"):
                    self.assertEqual(name in shown, test)

    def test_report(self):
        events = [{"event": "would_lock", "time": "2026-12-27T10:00:00.000", "gone_share": 0.97, "exit": "edge",
                   "seconds_since_seen": 64.0},
                  {"event": "returned", "after": 5, "likely_false_alarm": True},
                  {"event": "marked", "kind": "missed", "about": None},
                  {"event": "camera", "seconds": 75.0},
                  {"event": "looks", "votes": {"gone": 9, "here": 1}, "mean_top_score": 0.2,
                   "match_you": {"n": 4, "min": 0.6, "mean": 0.7, "max": 0.8}}]
        with tempfile.TemporaryDirectory() as folder:
            lines = [json.dumps(e) for e in events] + ['{"event": "cut sho']
            (Path(folder) / "events-2026-12-27.jsonl").write_text("\n".join(lines))
            text = report.build("2026-12-27", report.read("2026-12-27", folder))
        for part in ("Would have locked:          1", "back within seconds:      1", "marked as missed:       1",
                     "64-64 s", "1 min 15 s", "gone              9   90%", "mean 0.70", "walked out of the frame"):
            self.assertIn(part, text)
        self.assertIn("Nothing logged", report.build("2026-01-01", []))


if __name__ == "__main__":
    unittest.main()
