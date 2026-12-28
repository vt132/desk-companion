"""Runs the current detector and logic over a debug recording, to see what it would decide now.

Run: python replay.py data/debug/<recording> [--test] [--device CPU]     (--test: short timers)
Prints numbers only.
"""
import argparse
from datetime import datetime
from itertools import groupby
from pathlib import Path

import cv2
import no_telemetry  # noqa: F401  before openvino, which reports its use otherwise
import numpy as np
import openvino as ov

import hardware
import watcher
from debug_video import read
from engine import Engine
from motion import Motion
from settings import ROOT, load


def replay(folder, settings, models, samples=None):
    """Returns (events, looks); looks are (seconds, vote, score, motion, likeness).
    samples: embeddings to know you by, for recordings that don't contain a "Learn me"."""
    rows = [r for r in read(folder) if (r["event"] == "look" and r.get("frame")) or (r["event"] == "state" and r["to"] == "ACTIVE")
            or r["event"] == "learning"]
    start = datetime.fromisoformat(rows[0]["time"]).timestamp()
    events, looks, now = [], [], 1000.0
    engine = Engine(settings, lambda e: events.append((round(now - 1000, 1), e)))
    engine.tick(now - 60, 0)
    if samples and settings.samples == "fixed":
        engine.galleries["colour"].learn(samples)
    times = [datetime.fromisoformat(r["time"]).timestamp() for r in rows if r["event"] == "look"]
    engine.pace = min(settings.looks_per_second, 1 / float(np.median(np.diff(times))))
    recently = max(3, 5 / engine.pace)
    motions = {"colour": Motion(settings.still_window), "infrared": Motion(settings.still_window)}
    for row in rows:
        now = 1000.0 + datetime.fromisoformat(row["time"]).timestamp() - start
        if row["event"] == "learning":
            if settings.samples == "fixed":
                engine.start_learning(now)
            continue
        if row["event"] == "state":  # your input came back
            engine.tick(now, 0)
            continue
        engine.tick(now, row["idle"])
        picture = cv2.imdecode(np.fromfile(folder / row["frame"], np.uint8), cv2.IMREAD_UNCHANGED)
        kind = row.get("camera") or "infrared"
        motion = motions[kind]
        if row.get("why"):
            look = {"clear": False, "why": row["why"], "camera": kind}
        else:
            people = models.people(picture)
            motion.add(now, watcher.as_grey(picture))
            look = {"clear": True, "camera": kind, "dark": row.get("dark", False), "people": people, "motion": [motion.of(b) for b, _ in people],
                    "moving": [motion.of(b, recently) for b, _ in people],
                    "embeddings": [models.embed(picture, b) if s >= 0.5 else None for b, s in people]}
        vote = engine.look(now, look)
        best = max(range(len(look.get("people", []))), key=lambda i: look["people"][i][1], default=None)
        looks.append((now - 1000, vote.value, *((None,) * 3 if best is None else
                      (look["people"][best][1], look["motion"][best], look["likeness"][best]))))
    return events, looks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--test", action="store_true")
    parser.add_argument("--device", default="auto", help="auto, NPU, GPU or CPU")
    args = parser.parse_args()
    settings = load(ROOT / ("config-test.toml" if args.test else "config.toml"))
    chosen = hardware.choose(ov.Core(), lambda name: watcher.Models(device=name), args.device)
    print(f"on {chosen.name}, {1000 * chosen.seconds:.0f} ms per look")
    events, looks = replay(args.folder, settings, chosen.models)
    spread = lambda values: f"{min(values):.2f}-{max(values):.2f}" if values else "-"
    for vote, run in groupby(looks, key=lambda k: k[1]):
        run = list(run)
        columns = [spread([k[i] for k in run if k[i] is not None]) for i in (2, 3, 4)]
        print(f"{run[0][0]:6.1f} s  {vote:11s} x{len(run):<4d} score {columns[0]}  movement {columns[1]}%  like you {columns[2]}")
    for t, e in events:
        if e["event"] in ("state", "would_lock", "countdown_cancelled"):
            print(f"{t:6.1f} s  {e}")


if __name__ == "__main__":
    main()
