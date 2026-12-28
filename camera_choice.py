"""Which camera to use: the normal one by default, infrared when it's dark or the normal one doesn't work.

Many PCs have no infrared camera. Then the normal one is used in the dark too, and engine.py doesn't trust an empty picture.
"""


class CameraChoice:
    DARK_RETRY, FAILED_RETRY, DARK_LOOKS = 600, 60, 3

    def __init__(self, mode="auto", dark_below=45):
        if mode not in ("auto", "colour", "infrared"):
            raise ValueError(f"camera must be auto, colour or infrared, not {mode!r}")
        self.mode, self.dark_below = mode, dark_below
        self.infrared_until = float("-inf")
        self.no_infrared_until = float("-inf")
        self.colour_failed = float("-inf")
        self.dark_looks = 0

    def pick(self, now):
        """The camera to open now."""
        self.dark_looks = 0
        if self.mode != "auto":
            return self.mode
        return "infrared" if now < self.infrared_until else "colour"

    def is_dark(self, kind, brightness):
        return kind == "colour" and bool(brightness < self.dark_below)

    def too_dark(self, now, kind, brightness):
        """Call for every picture. True: switch to infrared."""
        if self.mode != "auto" or kind != "colour" or now < self.no_infrared_until:
            return False
        self.dark_looks = self.dark_looks + 1 if self.is_dark(kind, brightness) else 0
        if self.dark_looks < self.DARK_LOOKS:
            return False
        self.infrared_until = now + self.DARK_RETRY
        return True

    def failed(self, now, kind):
        """The camera didn't open or stopped sending. True: the other one is worth a try."""
        if self.mode != "auto":
            return False
        if kind == "colour":
            self.colour_failed = now
            self.infrared_until = now + self.FAILED_RETRY
            return now >= self.no_infrared_until
        self.no_infrared_until, self.infrared_until = now + self.DARK_RETRY, float("-inf")
        return now - self.colour_failed > self.FAILED_RETRY
