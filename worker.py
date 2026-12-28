"""Starts, stops and supervises the camera process (watcher.py)."""
import json
import queue
import subprocess
import threading
import time

BACKOFF = (2, 5, 15, 60, 300)


class Worker:
    START_LIMIT = 90  # for each device it tries; the first ever start compiles the models
    MAX_CRASHES = 3   # in a row on the same device before trying the next one
    SILENT_LIMIT = 10
    CLOSE_LIMIT = 5
    LINGER = 60       # keep the process this long after the camera closes, then free its memory

    def __init__(self, command, log, error_file):
        self.command, self.log, self.error_file = command, log, error_file
        self.process = None
        self.messages = queue.Queue()
        self.failures = 0
        self.retry_at = 0.0
        self.camera_on = False  # as confirmed by the process
        self.camera_since = None
        self.camera_kind = "infrared"
        self.hardware = None    # the "ready" message: device, name, ms, pace
        self.busy = False       # the PC is too slow at the moment
        self.problem = None     # why there are no looks, until there is one
        self.skip = []          # devices that crashed the process
        self.trying, self.crashes = None, 0
        self.record_to = None   # folder for a debug recording, or None
        self._forget()

    def _forget(self):
        self.ready, self.sent, self.sent_at, self.heard, self.off_since = False, None, 0.0, 0.0, None
        self.record_sent = None

    # ------------------------------------------------------------ process
    def _start(self, now):
        self._forget()
        self.messages = queue.Queue()
        with open(self.error_file, "a", encoding="utf-8") as errors:
            command = self.command + (["--skip", *self.skip] if self.skip else [])
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors,
                                            text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW)
        self.heard = now
        threading.Thread(target=self._read, args=(self.process, self.messages), daemon=True).start()

    @staticmethod
    def _read(process, messages):
        with process.stdout:
            for line in process.stdout:
                try:
                    messages.put(json.loads(line))
                except ValueError:
                    pass
        messages.put({"type": "closed"})

    def _send(self, command, now):
        if self.sent == command:
            return
        try:
            self.process.stdin.write(command + "\n")
            self.process.stdin.flush()
        except OSError:
            return  # the reader thread reports the closed process
        self.sent, self.sent_at = command, now

    def _update_recording(self):
        if self.record_to != self.record_sent:
            try:
                self.process.stdin.write(f"record {self.record_to or ''}".strip() + "\n")
                self.process.stdin.flush()
            except OSError:
                return
            self.record_sent = self.record_to

    def _crashed(self):
        """A driver can take the whole process down, so the next start has to know which device to leave out."""
        self.crashes += 1
        if self.trying and self.trying not in self.skip and (not self.ready or self.crashes >= self.MAX_CRASHES):
            self.skip.append(self.trying)
            self.crashes = 0
            self.log({"event": "hardware_skipped", "device": self.trying})

    def _fail(self, now, why):
        delay = BACKOFF[min(self.failures, len(BACKOFF) - 1)]
        self.failures += 1
        self.retry_at = now + delay
        self.problem = why
        self.log({"event": "camera_problem", "why": why, "retry_in": delay})
        self.kill(now)

    def kill(self, now=None):
        """End the process at once. This also releases the camera."""
        if self.process is not None:
            self.process.kill()
            self.process.wait(5)
            self.process.stdin.close()
            self.process = None
        self._camera(False, time.monotonic() if now is None else now)

    def _camera(self, on, now, kind=None):
        if self.camera_on and (not on or kind != self.camera_kind):
            self.log({"event": "camera", "seconds": round(now - self.camera_since, 1), "kind": self.camera_kind})
            self.camera_on = False
        if on and not self.camera_on:
            self.camera_since, self.camera_kind = now, kind
        self.camera_on = on

    # ------------------------------------------------------------ called by the main loop
    def update(self, now, mode):
        """Move towards mode ('off', 'standby' or 'on') and return new looks."""
        if self.process is None:
            if mode == "on" and now >= self.retry_at:
                self._start(now)
            return []
        looks = []
        while self.process is not None:
            try:
                message = self.messages.get_nowait()
            except queue.Empty:
                break
            self.heard = now
            kind = message["type"]
            if kind == "trying":
                self.trying = message["device"]
            elif kind == "ready":
                self.ready = True
                hardware = {k: message[k] for k in ("device", "name", "pace") if k in message}
                if hardware and hardware != self.hardware and "ms" in message:
                    self.log({"event": "hardware", **hardware, "ms": message["ms"]})
                self.hardware, self.busy = hardware or None, False
            elif kind == "pace":
                self.hardware, self.busy = {**(self.hardware or {}), "pace": message["pace"]}, message["busy"]
                self.log({"event": "pace", "pace": message["pace"], "busy": message["busy"]})
            elif kind == "camera":
                self._camera(message["on"], now, message.get("kind", "infrared"))
            elif kind == "note":
                self.log({"event": "camera_note", "message": message["message"]})
            elif kind == "look":
                self.failures, self.crashes, self.problem = 0, 0, None
                if mode == "on":
                    looks.append(message)
            elif kind == "error":
                if self.ready and message.get("hardware"):
                    self._crashed()
                elif not self.ready:  # it tried everything that was left, so start from the top next time
                    self.skip.clear()
                self._fail(now, message["message"])
            elif kind == "closed":
                self._crashed()
                self._fail(now, "the camera process ended by itself")
        if self.process is None:
            return looks

        if not self.ready:
            if now - self.heard > self.START_LIMIT:
                self._crashed()
                self._fail(now, "the camera process did not start in time")
            return looks
        self._update_recording()
        if mode == "on":
            self.off_since = None
            if self.sent != "on":
                self._send("on", now)
                self.heard = now
            elif now - self.heard > self.SILENT_LIMIT:
                self._fail(now, "the camera process stopped answering")
            return looks
        if self.sent == "on":
            self._send("off", now)
        if self.camera_on and now - self.sent_at > self.CLOSE_LIMIT:
            self._fail(now, "the camera did not close in time")
            return looks
        if mode == "standby":
            self.off_since = None
        elif self.off_since is None:
            self.off_since = now
        elif now - self.off_since > self.LINGER and not self.camera_on:
            self.kill(now)
        return looks
