"""Choosing a device and a pace, with made-up devices. Also the picture formats."""
import asyncio
import io
import json
import sys
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hardware
from hardware import Choice, HardwareError, Pace

INTEL, NVIDIA = ("Intel(R) Iris(R) Xe Graphics (iGPU)", "INTEGRATED"), ("NVIDIA GeForce (dGPU)", "DISCRETE")
CPU, NPU, ARC = ("Some CPU", "INTEGRATED"), ("Intel(R) AI Boost", "INTEGRATED"), ("Intel(R) Arc(TM) A770 (dGPU)", "DISCRETE")


class Core:
    def __init__(self, **devices):
        self.devices = {name.replace("_", "."): v for name, v in devices.items()}
        self.available_devices = list(self.devices)

    def get_property(self, device, key):
        if self.devices[device] is None:
            raise RuntimeError("driver problem")
        return self.devices[device][key != "FULL_DEVICE_NAME"]


class Models:
    """Answers like the real ones, unless told otherwise."""

    def __init__(self, fault=None):
        self.fault = fault
        self.detector = SimpleNamespace(get_output_tensor=lambda _: SimpleNamespace(data=self.raw))

    def people(self, picture):
        self.raw = np.full((1, 10, 85), np.nan if self.fault == "nan" else 7.0 if self.fault == "wild" else 0.5)

    def embed(self, picture, box):
        v = np.ones(8) if self.fault == "same" else np.random.default_rng(int(picture.sum())).normal(size=8)
        return (v / np.linalg.norm(v)).tolist()


class Choosing(unittest.TestCase):
    def names(self, core, *args, **kwargs):
        return [d for d, _ in hardware.candidates(core, *args, **kwargs)]

    def test_order_on_different_pcs(self):
        for devices, expected in (
                (dict(CPU=CPU, GPU_0=INTEL, GPU_1=NVIDIA, NPU=NPU), ["NPU", "GPU.0", "CPU"]),
                (dict(CPU=CPU, GPU=INTEL), ["GPU", "CPU"]),    # 11th to 14th gen
                (dict(CPU=CPU, GPU=NVIDIA), ["CPU"]),          # F series with a graphics card
                (dict(CPU=CPU, GPU=ARC), ["CPU"]),
                (dict(CPU=CPU), ["CPU"]),                      # AMD
                (dict(CPU=CPU, GPU=None, NPU=None), ["CPU"])):  # broken drivers
            self.assertEqual(self.names(Core(**devices)), expected)

    def test_asking_for_one(self):
        core = Core(CPU=CPU, GPU_0=INTEL, GPU_1=NVIDIA)
        self.assertEqual((self.names(core, "GPU"), self.names(core, "GPU.1")), (["GPU.0"], ["GPU.1"]))
        with self.assertRaisesRegex(HardwareError, "'NPU' not found, this PC has CPU, GPU.0, GPU.1"):
            self.names(core, "NPU")

    def test_crashed_devices_are_left_out(self):
        core = Core(CPU=CPU, NPU=NPU)
        self.assertEqual(self.names(core, skip=["NPU"]), ["CPU"])
        with self.assertRaisesRegex(HardwareError, "crashed"):
            self.names(core, skip=["NPU", "CPU"])

    def test_moves_on_when_one_fails(self):
        for fault in ("load", "nan", "wild", "same"):
            def load(device):
                if device == "NPU" and fault == "load":
                    raise RuntimeError("no driver")
                return Models(fault if device == "NPU" else None)
            told = []
            choice = hardware.choose(Core(CPU=CPU, NPU=NPU), load, tell=lambda **m: told.append(m["type"]))
            self.assertEqual((choice.device, choice.pace), ("CPU", 2.0), fault)
            self.assertEqual(told, ["trying", "note", "trying"])

    def test_nothing_works(self):
        with self.assertRaisesRegex(HardwareError, "nothing here can run the models. CPU: "):
            hardware.choose(Core(CPU=CPU), lambda device: Models("nan"))

    def test_missing_model_file_is_reported_as_such(self):
        def load(device):
            raise FileNotFoundError("models\\x.onnx is missing")
        with self.assertRaisesRegex(FileNotFoundError, "is missing"):
            hardware.choose(Core(CPU=CPU, NPU=NPU), load)


class PaceTest(unittest.TestCase):
    def test_pace_for(self):
        for seconds, limit, device, expected in ((0.05, 3, "NPU", 3), (0.05, 3, "CPU", 2), (0.4, 3, "CPU", 1.5), (0.7, 3, "CPU", 1.0),
                                                 (0.89, 3, "GPU", 1.0), (0.95, 3, "CPU", None), (0.05, 0.5, "NPU", 0.5)):
            self.assertEqual(hardware.pace_for(seconds, limit, device), expected, (seconds, device))

    def test_slows_down_and_recovers(self):
        pace = Pace(Choice(None, "CPU", "", seconds=0.2, detect=0.1, pace=2.0), 3.0)
        feed = lambda seconds: [pace.value for _ in range(15) if pace.add(seconds)]
        self.assertEqual(feed(0.1), [])
        self.assertEqual((feed(0.25), pace.busy), ([1.2], False))
        self.assertEqual((feed(2.0), pace.value, pace.busy), ([1.0], 1.0, True))
        self.assertEqual((feed(0.1), pace.busy), ([2.0], False))

    def test_one_slow_look_changes_nothing(self):
        pace = Pace(Choice(None, "NPU", "", seconds=0.04, detect=0.02, pace=3.0), 3.0)
        self.assertFalse(any(pace.add(5.0 if i == 10 else 0.02) for i in range(60)))


class CameraProcess(unittest.TestCase):
    """The real loop of watcher.py with a made-up camera and models. Goes through JSON, as in real use."""

    def run_loop(self, brightness, infrared, seconds=4):
        import watcher

        class Camera:
            def __init__(self, kind):
                self.kind = kind

            async def open(self):
                if self.kind == "infrared" and not infrared:
                    raise RuntimeError("no infrared camera found")

            def picture(self):
                size = (360, 640) if self.kind == "infrared" else (360, 640, 3)
                return np.random.randint(brightness - 10, brightness + 11, size, np.uint8)

            async def close(self):
                pass

        class Seeing(Models):
            def people(self, picture, floor=0.1):
                super().people(picture)
                return [([0.3, 0.2, 0.4, 0.8], 0.9)]

        def commands():
            yield "on\n"
            time.sleep(seconds)
            yield "quit\n"

        output = io.StringIO()
        with mock.patch.multiple(watcher, Camera=Camera, Models=lambda device: Seeing(), ov=SimpleNamespace(Core=lambda: Core(CPU=CPU))), \
                mock.patch("sys.stdout", output), mock.patch("sys.stdin", commands()):
            asyncio.run(watcher.main())
        return [json.loads(line) for line in output.getvalue().splitlines()]

    def test_dark_room_without_infrared_camera(self):
        messages = self.run_loop(brightness=30, infrared=False)
        self.assertEqual([m["message"] for m in messages if m["type"] == "note"],
                         ["too dark for the normal camera (brightness 30)", "infrared camera failed: no infrared camera found"])
        looks = [m for m in messages if m["type"] == "look"]
        self.assertGreater(len(looks), 3)
        self.assertTrue(all(m["dark"] and m["camera"] == "colour" for m in looks))
        self.assertEqual(messages[-1]["type"], "look")

    def test_dark_room_with_infrared_camera(self):
        looks = [m for m in self.run_loop(brightness=30, infrared=True) if m["type"] == "look"]
        self.assertEqual((looks[-1]["camera"], looks[-1]["dark"]), ("infrared", False))

    def test_light_room(self):
        messages = self.run_loop(brightness=120, infrared=False, seconds=2.5)
        self.assertEqual([m["type"] for m in messages[:3]], ["trying", "ready", "camera"])
        self.assertEqual((messages[1]["device"], messages[1]["pace"]), ("CPU", 2.0))
        self.assertFalse(any(m["dark"] for m in messages if m["type"] == "look"))


class Formats(unittest.TestCase):
    def test_every_format_gives_the_same_picture(self):
        import watcher
        from winrt.windows.graphics.imaging import BitmapPixelFormat as F
        ramp = np.linspace(30, 220, 64).astype(np.uint8)
        bgr = np.dstack([np.tile(ramp, (36, 1)), np.tile(ramp[::-1], (36, 1)), np.full((36, 64), 120, np.uint8)])
        grey = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        i420 = cv2.cvtColor(bgr, cv2.COLOR_BGR2YUV_I420)
        uv = i420[36:].reshape(2, -1)
        nv12 = np.concatenate([i420[:36].ravel(), uv.T.ravel()])
        yuy2 = np.zeros((36, 64, 2), np.uint8)
        yuy2[..., 0] = i420[:36]
        chroma = uv.reshape(2, 18, 32).repeat(2, 1)
        yuy2[:, 0::2, 1], yuy2[:, 1::2, 1] = chroma
        for layout, raw in ((F.NV12, nv12), (F.YUY2, yuy2), (F.BGRA8, cv2.cvtColor(bgr, cv2.COLOR_BGR2BGRA)),
                            (F.RGBA8, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGBA))):
            picture = watcher.decode(raw.tobytes(), 64, 36, layout)
            self.assertEqual(picture.shape, (36, 64, 3))
            self.assertLess(np.abs(picture.astype(int) - bgr).mean(), 4, layout.name)
        self.assertTrue((watcher.decode(grey.tobytes(), 64, 36, F.GRAY8) == grey).all())


if __name__ == "__main__":
    unittest.main()
