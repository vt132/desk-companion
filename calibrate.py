"""Guided calibration: which detector tells you from an empty chair?

Run: python calibrate.py     (about 5 minutes, follow the prompts)
Images stay in memory. Only scores are saved, in data/calibration.json.
"""
import argparse
import asyncio
import json
import time

import numpy as np
import cv2
import no_telemetry  # noqa: F401  before openvino, which reports its use otherwise
import openvino as ov

import watcher

SCENES = [  # key, instruction, somebody there?, seconds to get into place
    ("normal", "Sit normally and look at this screen", True, 2),
    ("lean_back", "Lean back as you do when reading", True, 3),
    ("turned", "Turn to your other monitor, or look away", True, 3),
    ("reading", "Look down, as if reading paper on the desk", True, 3),
    ("empty", "Leave the frame completely. Chair empty, no jacket on it", False, 10),
    ("jacket", "Hang a jacket on the chair, then leave the frame", False, 15),
    ("dark_you", "Lights off, sit normally", True, 5),
    ("dark_empty", "Lights off, leave the frame", False, 12),
    ("colleague", "Someone else sits in your chair", True, 5),
]


def stretch(grey):
    low, high = np.percentile(grey, (1, 99))
    return np.clip((grey.astype(np.float32) - low) * 255 / max(high - low, 1), 0, 255).astype(np.uint8)


class Detectors:
    def __init__(self):
        self.models = {"nano": watcher.Models("yolox_nano.onnx", 416)}
        core = ov.Core()
        for name, size in (("tiny", 416), ("s", 640)):
            other = object.__new__(watcher.Models)
            other.SIZE = size
            other.detector = watcher.Models._load(core, f"yolox_{name}.onnx", [1, 3, size, size], "NPU")
            grid = [(np.stack(np.meshgrid(np.arange(size // k), np.arange(size // k)), -1).reshape(-1, 2), k)
                    for k in (8, 16, 32)]
            other.cells = np.concatenate([c for c, _ in grid])
            other.strides = np.concatenate([np.full((len(c), 1), k) for c, k in grid])
            self.models[name] = other
        pose = watcher.ROOT.parent / "npu-arcade" / "models" / "movenet.onnx"
        self.pose = None
        if pose.exists():
            model = core.read_model(pose)
            model.reshape([1, 192, 192, 3])
            self.pose = core.compile_model(model, "NPU").create_infer_request()

    def scores(self, grey):
        out = {}
        for name, model in self.models.items():
            for prep, image in (("raw", grey), ("stretch", stretch(grey))):
                people = model.people(image, floor=0.01)
                out[f"{name}/{prep}"] = people[0][1] if people else 0.0
        if self.pose:
            square = np.zeros((192, 192), np.uint8)
            square[42:150] = cv2.resize(watcher.as_grey(grey), (192, 108), interpolation=cv2.INTER_AREA)
            self.pose.infer([np.repeat(square[None, :, :, None], 3, 3).astype(np.int32)])
            out["pose/head+shoulders"] = float(self.pose.get_output_tensor(0).data[0, 0, :7, 2].mean())
        return out

    def fingerprint(self, grey):
        people = self.models["nano"].people(grey, floor=0.05)
        return self.models["nano"].embed(grey, people[0][0]) if people else None


async def record(seconds, kind):
    camera, frames = watcher.Camera(kind), []
    try:
        await camera.open()
        start = time.monotonic()
        next_look = start + watcher.WARMUP[kind]
        while time.monotonic() < start + watcher.WARMUP[kind] + seconds:
            grey = camera.picture() if time.monotonic() >= next_look else None
            if grey is not None:
                frames.append(grey)
                next_look += 0.25
            await asyncio.sleep(0.02)
    finally:
        await camera.close()
    return frames


def summarise(results):
    """For each detector: worst person scene against best empty scene. A positive gap is usable."""
    rows = []
    for name in next(iter(results.values()))["scores"]:
        there = {k: np.percentile(r["scores"][name], 10) for k, r in results.items() if r["there"]}
        empty = {k: np.percentile(r["scores"][name], 90) for k, r in results.items() if not r["there"]}
        if there and empty:
            low, high = min(there, key=there.get), max(empty, key=empty.get)
            rows.append((there[low] - empty[high], name, there[low], low, empty[high], high))
    return sorted(rows, reverse=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=6, help="recording time per scene")
    parser.add_argument("--camera", choices=("infrared", "colour"), default="infrared")
    parser.add_argument("--no-wait", action="store_true", help="skip the time to get into place (for testing)")
    args = parser.parse_args()
    print("Loading models...")
    detectors, results, prints = Detectors(), {}, {}
    print("\nPress Enter to start each scene, or type s to skip it. A beep marks the end.\n")
    for key, text, there, wait in SCENES:
        if input(f"{text} [{wait} s to get ready] ").strip().lower() == "s":
            continue
        time.sleep(0 if args.no_wait else wait)
        frames = asyncio.run(record(args.seconds, args.camera))
        print("\a  recorded, camera off")
        if not frames:
            print("  no usable pictures, scene skipped")
            continue
        scores = [detectors.scores(f) for f in frames]
        results[key] = {"there": there, "brightness": round(float(np.mean([f.mean() for f in frames])), 1),
                        "scores": {n: [round(float(s[n]), 3) for s in scores] for n in scores[0]}}
        prints[key] = [p for p in map(detectors.fingerprint, frames[::3]) if p]

    print("\nDetector               gap   worst with someone     best when empty")
    for gap, name, low, low_key, high, high_key in (summarise(results) if results else []):
        print(f"{name:20s} {gap:+.2f}   {low:.2f} ({low_key})".ljust(50) + f"{high:.2f} ({high_key})")
    similarity = {}
    if prints.get("normal"):
        you = np.array(prints["normal"])
        for key, values in prints.items():
            if values:
                similarity[key] = round(float((np.array(values) @ you.T).mean()), 3)
        print("\nFingerprint similarity to you sitting normally:", similarity)
    path = watcher.ROOT / "data" / "calibration.json"
    path.write_text(json.dumps({"scenes": results, "similarity": similarity}, indent=1), encoding="utf-8")
    print(f"\nSaved scores to {path}")


if __name__ == "__main__":
    main()
