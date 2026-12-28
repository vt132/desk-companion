"""Which camera to use: the normal one by default, infrared when it's dark or the normal one doesn't work."""


class CameraChoice:
    DARK_RETRY, FAILED_RETRY, DARK_LOOKS = 600, 60, 3

    def __init__(self, mode="auto", dark_below=45):
        if mode not in ("auto", "colour", "infrared"):
            raise ValueError(f"camera must be auto, colour or infrared, not {mode!r}")
        self.mode, self.dark_below = mode, dark_below
        self.infrared_until = float("-inf")
        self.dark_looks = 0

    def pick(self, now):
        """The camera to open now."""
        self.dark_looks = 0
        if self.mode != "auto":
            return self.mode
        return "infrared" if now < self.infrared_until else "colour"

    def too_dark(self, now, kind, brightness):
        """Call for every picture. True: switch to infrared."""
        if self.mode != "auto" or kind != "colour":
            return False
        self.dark_looks = self.dark_looks + 1 if brightness < self.dark_below else 0
        if self.dark_looks < self.DARK_LOOKS:
            return False
        self.infrared_until = now + self.DARK_RETRY
        return True

    def failed(self, now, kind):
        """The camera didn't open or stopped sending. True: try infrared instead."""
        if self.mode != "auto" or kind != "colour":
            return False
        self.infrared_until = now + self.FAILED_RETRY
        return True
