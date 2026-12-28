"""Turns a debug recording into video.mp4 and timeline.txt. The tray app runs this when a recording stops.

By hand: python debug_video.py data/debug/<recording> [--open]
"""
import argparse
import json
import os
from itertools import groupby
from pathlib import Path

import cv2
import numpy as np

COLOURS = {"here": (80, 185, 63), "unconfirmed": (34, 153, 210), "unknown": (158, 148, 139),  # BGR
           "gone": (73, 81, 248), "object": (247, 113, 163)}
SPEED = 4  # playback speed
WIDTH, HEIGHT, PANEL = 640, 480, 120


def read(folder):
    rows = []
    for line in (folder / "looks.jsonl").read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass  # cut short by a crash
    return rows


def write(image, text, x, y, colour=(235, 235, 235), size=0.5):
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, colour, 1, cv2.LINE_AA)


def draw(row, picture, settings_still=2.5):
    canvas, height = np.zeros((HEIGHT + PANEL, WIDTH, 3), np.uint8), HEIGHT
    if picture is not None:
        if picture.ndim == 2:  # infrared is dim
            picture = cv2.cvtColor(np.clip(picture.astype(np.float32) * 1.8, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
        height = min(HEIGHT, round(WIDTH * picture.shape[0] / picture.shape[1]))
        canvas[:height] = cv2.resize(picture, (WIDTH, height))
    for x, y, w, h, score, motion, *likeness in row["people"]:
        likeness = likeness[0] if likeness else None
        still = motion is not None and motion < settings_still and (likeness is None or likeness < 0.6)
        colour = COLOURS["object"] if still else COLOURS["here"] if score >= 0.6 else (140, 140, 140)
        a, b = (int(x * WIDTH), int(y * height)), (int((x + w) * WIDTH) - 1, int((y + h) * height) - 1)
        cv2.rectangle(canvas, a, b, colour, 2 if score >= 0.55 else 1)
        moving = "movement ?" if motion is None else f"movement {motion:.1f}%"
        moving += "" if likeness is None else f", like you {likeness:.2f}"
        write(canvas, f"{score:.2f}  {moving}", a[0] + 4, max(a[1] + 18, 18), colour)
    colour = COLOURS[row["vote"]]
    cv2.rectangle(canvas, (0, HEIGHT), (10, HEIGHT + PANEL), colour, -1)
    write(canvas, f"{row['time'][11:19]}   {row['state']}   {row.get('camera') or ''}", 20, HEIGHT + 26, size=0.6)
    why = f" ({row['why']})" if row.get("why") else ""
    write(canvas, f"vote: {row['vote']}{why}", 20, HEIGHT + 54, colour, 0.6)
    gone = "window not full" if row["gone_share"] is None else f"{100 * row['gone_share']:.0f}% of the window says gone"
    write(canvas, f"no input for {row['idle']} s,  {gone}", 20, HEIGHT + 82)
    write(canvas, f"step: {row['step'] or '-'}", 20, HEIGHT + 108)
    return canvas


def open_video(path, fps):
    size = (WIDTH, HEIGHT + PANEL)
    for backend, codec in ((cv2.CAP_MSMF, "H264"), (cv2.CAP_ANY, "mp4v")):
        video = cv2.VideoWriter(str(path), backend, cv2.VideoWriter_fourcc(*codec), fps, size)
        if video.isOpened():
            return video
    raise RuntimeError("no video encoder available")


def timeline(rows):
    """Readable text: events, and runs of equal votes with score and movement ranges."""
    lines = []
    for is_look, group in groupby(rows, key=lambda r: r["event"] == "look"):
        group = list(group)
        if not is_look:
            for r in group:
                details = {k: v for k, v in r.items() if k not in ("time", "step", "event")}
                if r["event"] == "step":
                    lines.append(f"\n{r['time'][11:19]}  ===== STEP: {r['name']} =====")
                elif r["event"] == "state":
                    lines.append(f"{r['time'][11:19]}  {r['from']} -> {r['to']}")
                elif r["event"] != "looks":
                    lines.append(f"{r['time'][11:19]}  {r['event']} {details or ''}".rstrip())
            continue
        for vote, run in groupby(group, key=lambda r: r["vote"]):
            run = list(run)
            best = [max(r["people"], key=lambda p: p[4]) for r in run if r["people"]]
            text = f"{run[0]['time'][11:19]}    {vote:11s} x{len(run):<4d}"
            if best:
                text += f" top score {min(p[4] for p in best):.2f}-{max(p[4] for p in best):.2f}"
                moves = [p[5] for p in best if p[5] is not None]
                text += f", movement {min(moves):.1f}-{max(moves):.1f}%" if moves else ""
                like = [p[6] for p in best if len(p) > 6 and p[6] is not None]
                text += f", like you {min(like):.2f}-{max(like):.2f}" if like else ""
            lines.append(text)
    return "\n".join(lines).strip() + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--open", action="store_true", help="show the folder when finished")
    args = parser.parse_args()
    rows = read(args.folder)
    (args.folder / "timeline.txt").write_text(timeline(rows), encoding="utf-8")
    looks = [r for r in rows if r["event"] == "look"]
    if looks:
        video = open_video(args.folder / "video.mp4", 3 * SPEED)
        for row in looks:
            path = args.folder / row["frame"] if row["frame"] else None
            picture = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED) if path and path.exists() else None
            video.write(draw(row, picture))
        video.release()
    if args.open:
        os.startfile(args.folder)


if __name__ == "__main__":
    main()
