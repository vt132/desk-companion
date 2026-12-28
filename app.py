"""Desk companion, version 1: watches whether you're at the desk and shows when it WOULD have locked.

It never locks the PC. There is no locking code in this version. Logs are only saved in test mode, see save_logs.
"""
import argparse
import ctypes
import json
import logging
import logging.handlers
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import winreg
from datetime import date, datetime, timedelta
from pathlib import Path

import pystray
from PIL import Image, ImageDraw

import presence
import report
from engine import Engine
from settings import ROOT, load
from worker import Worker

RUN_KEY, RUN_NAME = r"Software\Microsoft\Windows\CurrentVersion\Run", "DeskCompanion"
KEEP_TRACE_DAYS = 7
LOOKS = {  # state: (colour, text)
    "ACTIVE": ("#3fb950", "You're here (camera off)"),
    "WATCHING": ("#58a6ff", "Idle, watching (camera on)"),
    "SETTLED": ("#3fb950", "You're here, checking now and then"),
    "CHECKING": ("#d29922", "Not sure you're there (camera on)"),
    "COUNTDOWN": ("#f85149", "Nobody there, about to decide you left"),
    "AWAY": ("#a371f7", "You're away, would have locked (camera off)"),
    "BLIND": ("#8b949e", "Can't tell, will retry"),
    "PAUSED": ("#6e7681", "Paused"),
    "LOCKED": ("#6e7681", "Windows is locked"),
}


# ---------------------------------------------------------------- start with Windows
def autostart_command():
    return f'"{Path(sys.executable).with_name("pythonw.exe")}" "{ROOT / "app.py"}"'


def autostart_enabled():
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY) as key:
            return winreg.QueryValueEx(key, RUN_NAME)[0] == autostart_command()
    except FileNotFoundError:
        return False


def set_autostart(enabled):
    with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY, 0, winreg.KEY_SET_VALUE) as key:
        if enabled:
            winreg.SetValueEx(key, RUN_NAME, 0, winreg.REG_SZ, autostart_command())
        else:
            try:
                winreg.DeleteValue(key, RUN_NAME)
            except FileNotFoundError:
                pass


# ---------------------------------------------------------------- event log
class EventLog:
    def __init__(self, folder, name="events", on=True):
        self.folder, self.name, self.on = Path(folder), name, on
        self.lock = threading.Lock()

    def __call__(self, event):
        if not self.on:
            return
        now = datetime.now()
        line = json.dumps({"time": now.isoformat(timespec="milliseconds"), **event})
        with self.lock, open(self.folder / f"{self.name}-{now.date()}.jsonl", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    @staticmethod
    def delete(folder, name, older_than_days):
        oldest = date.today() - timedelta(days=older_than_days)
        for path in Path(folder).glob(f"{name}-*.jsonl"):
            try:
                if date.fromisoformat(path.stem[len(name) + 1:]) < oldest:
                    path.unlink()
            except ValueError:
                pass  # not one of ours


def clean(data, settings, root=ROOT / "data"):
    """Delete old logs and recordings, of normal use and test mode alike."""
    folders = (root, root / "test") if data in (root, root / "test") else (data,)
    for folder in folders:
        EventLog.delete(folder, "events", settings.keep_logs_days)
        EventLog.delete(folder, "trace", KEEP_TRACE_DAYS)
        DebugRecording.delete(folder / "debug", settings.keep_debug_days)
        summary = folder / "report.txt"  # written by "Today's report"
        if summary.exists() and time.time() - summary.stat().st_mtime > 86400 * settings.keep_logs_days:
            summary.unlink()


# ---------------------------------------------------------------- debug recording
class DebugRecording:
    """One folder per recording: pictures (written by watcher.py) and the matching numbers."""
    NAME = re.compile(r"\d{4}-\d{2}-\d{2}_\d{6}")

    def __init__(self, root, minutes):
        started = datetime.now()
        self.folder = root / f"{started:%Y-%m-%d_%H%M%S}"
        self.folder.mkdir(parents=True)
        self.ends = started + timedelta(minutes=minutes)
        self.step = ""

    def write(self, row):
        with open(self.folder / "looks.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"time": datetime.now().isoformat(timespec="milliseconds"), "step": self.step, **row}) + "\n")

    @classmethod
    def delete(cls, root, older_than_days=0):
        """Delete recordings; only folders named by this class are touched."""
        limit, deleted = datetime.now() - timedelta(days=older_than_days), 0
        for folder in root.glob("*"):
            if folder.is_dir() and cls.NAME.fullmatch(folder.name) \
                    and datetime.strptime(folder.name, "%Y-%m-%d_%H%M%S") <= limit:
                shutil.rmtree(folder, ignore_errors=True)
                deleted += 1
        return deleted


# ---------------------------------------------------------------- main loop
class Companion:
    STEPS = ("Leaving, chair empty", "Leaving, jacket on the chair", "Staying, reading", "Teams call", "Back / none")

    def __init__(self, data, run_for=None, test=False):
        self.settings = load(ROOT / ("config-test.toml" if test else "config.toml"))
        self.data, self.run_for, self.test = data, run_for, test
        self.log = EventLog(data, on=self.settings.save_logs)
        self.trace = EventLog(data, "trace", on=self.settings.save_logs)  # numbers for every look, to explain mistakes
        self.engine = Engine(self.settings, self.record)
        python = Path(sys.executable).with_name("python.exe")
        self.worker = Worker([str(python), str(ROOT / "watcher.py"), str(self.settings.looks_per_second),
                              str(self.settings.still_window), self.settings.camera, str(self.settings.dark_below), self.settings.device],
                             self.record, data / "watcher-errors.log")
        self.fixed_samples = self.settings.samples == "fixed"
        self.jobs = queue.Queue()  # menu clicks, handled on the loop thread
        self.debug = None
        self.filming = None  # the footage.py process during a demo recording
        self.debug_root = data / "debug"
        self.cleaned = None  # the day old files were last deleted
        self.pause_until = 0.0
        self.last_decision = None
        self.stopping = threading.Event()
        self.shown = None
        self.icon = pystray.Icon("desk-companion", self.picture("ACTIVE"), "Desk companion", self.menu())

    def record(self, event):
        if event["event"] in ("would_lock", "countdown_cancelled"):
            self.last_decision = {"event": event["event"], "time": datetime.now().isoformat(timespec="seconds")}
        self.log(event)
        if self.debug:
            self.debug.write(event)
        if event["event"] == "learned":
            self.tell(f"Learned you from {event['samples']} pictures." if event["ok"] else
                      f"Learning failed: {event['why']}. Choose Learn me to try again.")
        elif event["event"] == "samples_do_not_fit":
            self.tell("You look different from what I learned. Choose Learn me in the menu.")
        elif event["event"] == "camera_problem" and self.worker.failures == 3:  # once, not at every retry
            self.tell(f"I can't look: {event['why']}"[:250])

    def tell(self, text):
        try:
            self.icon.notify(text, "Desk companion")
        except Exception:  # a missing message must never stop the app
            logging.exception("notification")

    # ------------------------------------------------------------ loop
    def loop(self, icon):
        icon.visible = True
        self.record({"event": "started"})
        self.tell("I don't lock your PC yet, so keep Windows' own lock timer on."
                  + (" Choose Learn me in the menu, so that I can tell you from a jacket." if self.fixed_samples else ""))
        started = last = time.monotonic()
        try:
            while not self.stopping.is_set():
                try:
                    now = time.monotonic()
                    self.step(now, woke=now - last > 15)
                    last = now
                except Exception:
                    logging.exception("main loop")
                    self.worker.kill()  # never leave the camera on after an error
                    self.engine.stop(time.monotonic(), "LOCKED")
                    self.stopping.wait(5)
                    last = time.monotonic()
                if self.run_for and time.monotonic() - started > self.run_for:
                    break
                self.stopping.wait(0.1 if self.engine.camera == "on" else 0.5)
        finally:
            self.stop_debug(show=False)
            self.worker.kill()
            self.engine.stop(time.monotonic(), "PAUSED")
            self.record({"event": "stopped"})
            icon.stop()

    def step(self, now, woke):
        while not self.jobs.empty():
            self.jobs.get()()
        if self.cleaned != date.today() and self.debug is None:
            self.cleaned = date.today()
            clean(self.data, self.settings)
        if self.debug and datetime.now() >= self.debug.ends:
            self.stop_debug()
        self.worker.record_to = self.debug.folder if self.debug else None
        if woke:  # the PC slept: the camera connection and the evidence are stale
            self.record({"event": "woke_up"})
            self.worker.kill(now)
            self.engine.stop(now, "LOCKED")
        if time.time() < self.pause_until:
            self.engine.stop(now, "PAUSED")
        elif presence.locked():
            self.engine.stop(now, "LOCKED")
        else:
            self.engine.tick(now, presence.idle_seconds())
        looks = self.worker.update(now, self.engine.camera)
        if self.worker.hardware:
            self.engine.pace = self.worker.hardware["pace"]
        for look in looks:
            vote = self.engine.look(now, look)
            row = {"state": self.engine.state, "vote": vote.value, "why": look.get("why"), "camera": look.get("camera"),
                   "brightness": look.get("brightness"), "dark": look.get("dark", False),
                   "people": [[*box, score, m, None if k is None else round(k, 2)] for (box, score), m, k in
                              zip(look.get("people", []), look.get("motion", []), look.get("likeness", []))]}
            self.trace(row)
            if self.debug:
                gone = self.engine.decider.gone_evidence(now)
                self.debug.write({"event": "look", "frame": look.get("frame"), "idle": round(presence.idle_seconds()),
                                  "gone_share": None if gone is None else round(gone, 2), **row})
        self.show()

    # ------------------------------------------------------------ tray
    @staticmethod
    def picture(state, recording=False):
        image = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
        draw = ImageDraw.Draw(image)
        colour = LOOKS[state][0]
        draw.ellipse((21, 4, 43, 26), fill=colour)
        draw.pieslice((8, 30, 56, 86), 180, 360, fill=colour)
        if recording:
            draw.ellipse((40, 0, 64, 24), fill="#ff0000", outline="white", width=3)
        return image

    def status(self):
        text = LOOKS[self.engine.state][1]
        if self.engine.learning:
            return "Learning you: use the laptop, lean and look around"
        if self.worker.camera_on:
            text = text.replace("camera on", f"{'infrared' if self.worker.camera_kind == 'infrared' else 'normal'} camera on")
        if self.engine.state == "PAUSED" and self.pause_until:
            text += f" until {datetime.fromtimestamp(self.pause_until):%H:%M}"
        if not self.engine.gallery.trusted:
            text += " - choose Learn me"
        if self.debug:
            text += f" - RECORDING VIDEO until {self.debug.ends:%H:%M}"
        return text

    def runs_on(self):
        if self.worker.problem:
            return f"Problem: {self.worker.problem}"[:120]
        if not self.worker.hardware:
            return "Runs on: not started yet"
        hardware = self.worker.hardware
        text = f"Runs on: {hardware['name']}, {hardware['pace']:g} looks per second"
        return text + " - PC TOO BUSY" if self.worker.busy else text

    def show(self):
        text = self.status()
        if (text, self.runs_on()) != self.shown:
            self.shown = text, self.runs_on()
            self.icon.icon = self.picture(self.engine.state, self.debug is not None)
            self.icon.title = f"Desk companion: {text}"[:127]  # Windows allows no more
            self.icon.update_menu()

    def menu(self):
        item, menu = pystray.MenuItem, pystray.Menu
        return menu(
            item(lambda _: self.status(), None, enabled=False),
            item(lambda _: self.runs_on(), None, enabled=False),
            item("Still in testing: doesn't lock your PC" + (" - TEST TIMERS" if self.test else ""), None, enabled=False),
            menu.SEPARATOR,
            item("Pause", menu(item("30 minutes", lambda: self.pause(minutes=30)),
                               item("1 hour", lambda: self.pause(minutes=60)),
                               item("Until tomorrow (6:00)", lambda: self.pause()))),
            item("Resume", self.resume, enabled=lambda _: time.time() < self.pause_until),
            menu.SEPARATOR,
            item("That was wrong", lambda: self.mark("wrong"), visible=self.settings.save_logs,
                 enabled=lambda _: self.last_decision is not None),
            item("It missed me leaving", lambda: self.mark("missed"), visible=self.settings.save_logs),
            item("Today's report", self.open_report, visible=self.settings.save_logs),
            item("Debug recording", menu(
                item(f"Start (saves video, max {self.settings.debug_minutes:g} min)", lambda: self.jobs.put(self.start_debug),
                     enabled=lambda _: self.debug is None),
                item("Start demo (also films you all the time)", lambda: self.jobs.put(self.start_demo),
                     enabled=lambda _: self.debug is None),
                item("Stop and show", lambda: self.jobs.put(self.stop_debug), enabled=lambda _: self.debug is not None),
                menu.SEPARATOR,
                *(self.step_item(step) for step in self.STEPS),
                menu.SEPARATOR,
                item("Delete all recordings", lambda: self.jobs.put(self.delete_debug),
                     enabled=lambda _: self.debug is None))),
            item("Learn me (20 seconds, alone in view)", lambda: self.jobs.put(self.learn),
                 visible=self.fixed_samples,
                 enabled=lambda _: self.engine.learning is None and time.time() >= self.pause_until),
            item("Forget me", lambda: self.jobs.put(self.forget)),
            menu.SEPARATOR,
            item("Start with Windows", self.toggle_autostart, checked=lambda _: autostart_enabled()),
            item("Exit", self.exit))

    def pause(self, minutes=None):
        if minutes is None:
            now = datetime.now()
            until = now.replace(hour=6, minute=0, second=0, microsecond=0) + timedelta(days=1)
            self.pause_until = until.timestamp()
        else:
            self.pause_until = time.time() + 60 * minutes

    def resume(self):
        self.pause_until = 0.0

    def mark(self, kind):
        self.record({"event": "marked", "kind": kind, "about": self.last_decision if kind == "wrong" else None})

    def step_item(self, step):
        return pystray.MenuItem(f"Step: {step}", lambda: self.jobs.put(lambda: self.mark_step(step)), radio=True,
                                enabled=lambda _: self.debug is not None,
                                checked=lambda _: self.debug is not None and self.debug.step == step)

    def mark_step(self, step):
        if self.debug:
            self.debug.step = step
            self.record({"event": "step", "name": step})
            self.icon.update_menu()

    def start_debug(self):
        if self.debug is None:
            self.debug = DebugRecording(self.debug_root, self.settings.debug_minutes)
            self.record({"event": "debug_started", "folder": self.debug.folder.name})

    def start_demo(self):
        if self.debug is None:
            self.start_debug()
            with open(self.data / "watcher-errors.log", "a", encoding="utf-8") as errors:
                self.filming = subprocess.Popen(self.python("footage.py", self.debug.folder), stdin=subprocess.PIPE,
                                                stdout=subprocess.DEVNULL, stderr=errors, creationflags=subprocess.CREATE_NO_WINDOW)

    @staticmethod
    def python(script, *arguments):
        return [str(Path(sys.executable).with_name("python.exe")), str(ROOT / script), *map(str, arguments)]

    def stop_debug(self, show=True):
        if self.debug is None:
            return
        self.record({"event": "debug_stopped"})
        folder, self.debug = self.debug.folder, None
        filmed, self.filming = self.filming, None
        if filmed:
            filmed.stdin.close()  # it finishes the file and exits
        scripts = ["debug_video.py"] + (["demo_video.py"] if filmed else [])
        with open(self.data / "watcher-errors.log", "a", encoding="utf-8") as errors:
            for script in scripts:
                command = self.python(script, folder) + (["--open"] if show and script == scripts[-1] else [])
                subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=errors, creationflags=subprocess.CREATE_NO_WINDOW)

    def delete_debug(self):
        self.record({"event": "debug_deleted", "recordings": DebugRecording.delete(self.debug_root)})

    def learn(self):
        if self.engine.learning is None:
            self.engine.start_learning(time.monotonic())

    def forget(self):
        for gallery in self.engine.galleries.values():
            gallery.clear()
        self.engine.owner_embeddings.clear()
        self.record({"event": "gallery_cleared"})

    def open_report(self):
        today = date.today().isoformat()
        path = self.data / "report.txt"
        path.write_text(report.build(today, report.read(today, self.data)), encoding="utf-8")
        os.startfile(path)

    def toggle_autostart(self):
        set_autostart(not autostart_enabled())

    def exit(self):
        self.stopping.set()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", action="store_true", help="short timers, logs in data/test")
    parser.add_argument("--data", type=Path, help="folder for logs and recordings")
    parser.add_argument("--run-for", type=float, help="exit after this many seconds (for testing)")
    args = parser.parse_args()
    args.data = args.data or (ROOT / "data" / "test" if args.test else ROOT / "data")
    args.data.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s", handlers=[
        logging.handlers.RotatingFileHandler(args.data / "app.log", maxBytes=500_000, backupCount=2, encoding="utf-8")])

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    mutex = kernel32.CreateMutexW(None, False, "DeskCompanionSingleInstance")
    if ctypes.get_last_error() == 183:  # already running
        ctypes.windll.user32.MessageBoxW(None, "Desk companion is already running. Look for its icon in the tray.",
                                         "Desk companion", 0x40)
        return
    try:
        companion = Companion(args.data, args.run_for, args.test)
        companion.icon.run(setup=companion.loop)
    except Exception:
        logging.exception("could not start")
        raise
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(mutex))


if __name__ == "__main__":
    main()
