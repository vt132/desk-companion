"""Picks what runs the models and how many looks per second it can manage.

Order: the NPU, then Intel integrated graphics, then the CPU. Separate graphics cards are left free for other work.
A device is only used after it loaded both models and passed a short test, so a broken driver means the next one is tried.
"""
import statistics
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

KINDS = ("NPU", "GPU", "CPU")
CPU_LIMIT = 2.0            # looks per second on the CPU, to save heat and battery
CPU_THREADS = 4            # more threads cost more energy per look and gain little time
BUSY, BUSY_MAX = 0.6, 0.9  # share of the time spent computing: normally, and to still reach 1 look per second
TOO_BUSY = 1.6             # seconds per look; slower than this and the votes don't fill the window any more


class HardwareError(RuntimeError):
    """Nothing here can run the models, or it stopped working while running them."""


@dataclass
class Choice:
    models: object
    device: str      # OpenVINO's name, such as GPU.0
    name: str        # such as Intel(R) Graphics (iGPU)
    seconds: float   # for one whole look
    detect: float    # the part of it that every look needs
    pace: float      # looks per second


def describe(core):
    """[(device, name, usable)] for everything OpenVINO finds."""
    found = []
    for device in core.available_devices:
        try:
            name = core.get_property(device, "FULL_DEVICE_NAME")
            kind = device.split(".")[0]
            integrated = "INTEGRATED" in str(core.get_property(device, "DEVICE_TYPE")).upper()
            found.append((device, name, kind in ("NPU", "CPU") or (kind == "GPU" and "Intel" in name and integrated)))
        except Exception as error:  # a half-installed driver
            found.append((device, first_line(error), False))
    return found


def candidates(core, wanted="auto", skip=()):
    """[(device, name)] to try, best first. wanted: auto, NPU, GPU, CPU or an exact name such as GPU.1."""
    found = describe(core)
    if wanted in KINDS or wanted == "auto":
        chosen = [(d, n) for kind in KINDS for d, n, usable in found if usable and d.split(".")[0] == kind
                  and wanted in ("auto", kind)]
    else:
        chosen = [(d, n) for d, n, _ in found if d == wanted]
    if not chosen:
        raise HardwareError(f"device {wanted!r} not found, this PC has {', '.join(d for d, _, _ in found)}")
    left = [(d, n) for d, n in chosen if d not in skip]
    if not left:
        raise HardwareError(f"{', '.join(d for d, _ in chosen)} crashed while running the models")
    return left


def pace_for(seconds, limit, device):
    """Looks per second for this speed, or None if even 1 is too much."""
    if device.startswith("CPU"):
        limit = min(limit, CPU_LIMIT)
    if BUSY / seconds >= min(limit, 1.0):
        return round(min(limit, BUSY / seconds), 1)
    return min(limit, 1.0) if BUSY_MAX / seconds >= 1.0 else None


def self_test(models, runs=5):
    """Checks that the answers make sense and returns (seconds per look, seconds for the detector alone)."""
    rng = np.random.default_rng(0)
    pictures = [cells.repeat(40, 0).repeat(40, 1) for cells in rng.integers(0, 255, (2, 9, 16, 3), np.uint8)]
    box, prints, times = (0.25, 0.1, 0.5, 0.9), [], []
    for i in range(runs + 2):  # the first two are slower and not counted
        start = time.perf_counter()
        models.people(pictures[i % 2])
        middle = time.perf_counter()
        prints.append(np.array(models.embed(pictures[i % 2], box)))
        times.append((time.perf_counter() - start, middle - start))
        raw = models.detector.get_output_tensor(0).data
        if not np.isfinite(raw).all() or raw[..., 4:6].min() < -0.01 or raw[..., 4:6].max() > 1.01:
            raise HardwareError("the detector gave impossible numbers")
    if not np.isfinite(prints).all() or prints[0] @ prints[1] > 0.999:
        raise HardwareError("the likeness model gives the same answer for different pictures")
    return tuple(statistics.median(column) for column in zip(*times[2:]))


def choose(core, load, wanted="auto", skip=(), limit=3.0, tell=lambda **message: None):
    """load(device) returns the models. tell(...) is called before each attempt, in case it crashes the process."""
    failures = []
    for device, name in candidates(core, wanted, skip):
        tell(type="trying", device=device)
        try:
            models = load(device)
            seconds, detect = self_test(models)
            pace = pace_for(seconds, limit, device)
            if pace is None:
                raise HardwareError(f"too slow, {seconds:.1f} s per picture")
            return Choice(models, device, name, seconds, detect, pace)
        except FileNotFoundError:
            raise  # a missing model is missing for every device
        except Exception as error:
            failures.append(f"{device}: {first_line(error)}")
            tell(type="note", message=f"{name} can't be used: {first_line(error)}")
    raise HardwareError("nothing here can run the models. " + "; ".join(failures))


def first_line(error):
    lines = [line.strip() for line in str(error).splitlines() if line.strip()]
    return (lines[-1] if lines else type(error).__name__)[:150]


class Pace:
    """Follows how fast the hardware really is: other programs or a hot laptop can slow it down."""

    def __init__(self, choice, limit):
        self.choice, self.limit = choice, limit
        self.value, self.busy = choice.pace, False
        self.recent = deque(maxlen=15)

    def add(self, detect):
        """Call with the detector's seconds for every look. True when the pace changed."""
        self.recent.append(detect)
        if len(self.recent) < self.recent.maxlen:
            return False
        seconds = self.choice.seconds * statistics.median(self.recent) / self.choice.detect
        value, busy = pace_for(seconds, self.limit, self.choice.device) or 1.0, seconds > TOO_BUSY
        if abs(value - self.value) <= 0.2 * self.value and busy == self.busy:
            return False
        self.value, self.busy = value, busy
        self.recent.clear()
        return True
