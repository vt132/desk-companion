"""Puts demo footage next to what the app was doing. The tray app runs this when a demo recording stops.

By hand: python demo_video.py data/debug/<recording> [--speed 2] [--open]
"""
import argparse
import json
import os
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from app import LOOKS
from debug_video import read
from settings import ROOT, Settings

W, H, FPS = 1280, 720, 15
VIEW = (40, 108, 720, 540)  # where the footage goes: x, y, width, height
TITLES = {"Leaving, chair empty": "Leaves the desk, chair empty",
          "Leaving, jacket on the chair": "Leaves the desk, jacket stays on the chair",
          "Staying, reading": "Stays and reads, hands off the laptop", "Teams call": "On a video call, hands off the laptop"}
PLAIN = {"ACTIVE": "You're here", "WATCHING": "No input: checking who's there", "SETTLED": "You're here",
         "CHECKING": "Not sure you're there", "COUNTDOWN": "Nobody there: countdown", "AWAY": "You're away",
         "BLIND": "Can't tell, will retry", "PAUSED": "Paused", "LOCKED": "Windows is locked"}
BACK, INK, SOFT, LINE = "#14181f", "#f0f3f6", "#9aa4b0", "#2a313b"
OBJECT = LOOKS["AWAY"][0]


def font(size, bold=False):
    return ImageFont.truetype(f"C:/Windows/Fonts/{'seguisb' if bold else 'segoeui'}.ttf", size)


def icon(colour, size):
    k = 4 * size / 64
    image = Image.new("RGBA", (4 * size, 4 * size))
    draw = ImageDraw.Draw(image)
    draw.ellipse([v * k for v in (21, 4, 43, 26)], fill=colour)
    draw.pieslice([v * k for v in (8, 30, 56, 86)], 180, 360, fill=colour)
    return image.resize((size, size), Image.LANCZOS)


def wrapped(draw, xy, text, face, fill, width):
    """Draws text over as many lines as needed. Returns the y below it."""
    x, y, line = *xy, ""
    for word in text.split() + [None]:
        longer = f"{line} {word}".strip()
        if word is None or draw.textlength(longer, face) > width:
            draw.text((x, y), line, font=face, fill=fill)
            y, line = y + int(face.size * 1.3), word
        else:
            line = longer
    return y


class Demo:
    def __init__(self, rows, settings):
        for r in rows:
            r["t"] = datetime.fromisoformat(r["time"]).timestamp()
        self.s = settings
        self.end = max(r["t"] for r in rows)
        self.looks = [r for r in rows if r["event"] == "look"]
        self.states = [(r["t"], r["to"]) for r in rows if r["event"] == "state"]
        steps = [(r["t"], r["name"]) for r in rows if r["event"] == "step"] or [(rows[0]["t"], "")]
        ends = [t for t, _ in steps[1:]] + [self.end]
        self.scenes = [(TITLES.get(name, name), a, b) for (a, name), b in zip(steps, ends) if name != "Back / none" and b - a > 2]
        self.icons = {state: icon(colour, 120) for state, (colour, _) in LOOKS.items()}

    def state(self, t):
        return next((s for u, s in reversed(self.states) if u <= t), "ACTIVE")

    def idle(self, t):
        """Seconds without input, worked out from the newest look since the input stopped."""
        look = next((r for r in reversed(self.looks) if r["t"] <= t), None)
        since = next((u for u, s in reversed(self.states) if u <= t and s == "ACTIVE"), 0)
        return None if self.state(t) == "ACTIVE" or look is None or look["t"] < since else round(look["idle"] + t - look["t"])

    def sees(self, t, state):
        if state == "ACTIVE":
            return "The app isn't looking while you type"
        if state == "AWAY":
            return "The app has stopped looking"
        votes = Counter(r["vote"] for r in self.looks if t - 2 <= r["t"] <= t)
        if not votes:
            return "The app looks again in a moment"
        names = {"here": "you", "unconfirmed": "someone, maybe not you", "gone": "nobody", "object": "an object, not a person",
                 "unknown": "not sure"}
        return f"The app sees: {names[votes.most_common(1)[0][0]]}"

    def boxes(self, draw, t):
        look = next((r for r in reversed(self.looks) if t - 0.6 <= r["t"] <= t), None)
        x0, y0, width, height = VIEW
        for x, y, w, h, score, motion, like in (look["people"] if look and look.get("camera") == "colour" else []):
            if score < self.s.low_score:
                continue
            thing = motion is not None and motion < self.s.still_motion and like is not None and like < self.s.looks_different
            colour = OBJECT if thing else LOOKS["ACTIVE"][0]
            left, top = x0 + x * width, y0 + y * height
            draw.rectangle((left, top, min(left + w * width, x0 + width) - 1, min(top + h * height, y0 + height) - 1), outline=colour, width=3)
            label = ("object" if thing else "person") + ("" if like is None else f", {100 * like:.0f}% like you")
            face = font(18, True)
            draw.rectangle((left, top, left + draw.textlength(label, face) + 14, top + 28), fill=colour)
            draw.text((left + 7, top + 1), label, font=face, fill=BACK)

    def frame(self, scene, t, picture, speed):
        title, a, b = self.scenes[scene]
        state = self.state(t)
        colour = LOOKS[state][0]
        image = Image.new("RGB", (W, H), BACK)
        draw = ImageDraw.Draw(image)
        draw.text((40, 32), title or "Desk companion", font=font(38, True), fill=INK)
        if picture is not None:
            image.paste(Image.fromarray(cv2.cvtColor(cv2.resize(picture, VIEW[2:]), cv2.COLOR_BGR2RGB)), VIEW[:2])
        self.boxes(draw, t)
        image.paste(self.icons[state], (800, 108), self.icons[state])
        y = wrapped(draw, (800, 250), PLAIN[state], font(36, True), colour, 440) + 12
        idle = self.idle(t)
        y = wrapped(draw, (800, y), "Keyboard or mouse in use" if state == "ACTIVE" else "No keyboard or mouse" if idle is None
                    else f"No keyboard or mouse for {idle} s", font(26), INK, 440) + 6
        y = wrapped(draw, (800, y), self.sees(t, state), font(26), INK, 440) + 18
        if state == "AWAY":
            text, face = "Would have locked the laptop", font(26, True)
            draw.rounded_rectangle((800, y, 836 + draw.textlength(text, face), y + 48), 8, fill=colour)
            draw.text((818, y + 5), text, font=face, fill=BACK)
        x0, x1, u = 40, W - 40, a
        place = lambda v: x0 + (x1 - x0) * (v - a) / (b - a)
        draw.rectangle((x0, 664, x1, 676), fill=LINE)
        while u < t:
            draw.rectangle((place(u), 664, place(min(u + 0.25, t)), 676), fill=LOOKS[self.state(u)][0])
            u += 0.25
        draw.text((40, 684), f"{speed:g}x speed. Filmed separately for this demo: the app itself only looks when nobody is typing. "
                             "This version only logs, it never locks.", font=font(17), fill=SOFT)
        return image


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--speed", type=float, default=2)
    parser.add_argument("--out", type=Path, default=ROOT / "demo")
    parser.add_argument("--open", action="store_true")
    args = parser.parse_args()
    index = args.folder / "footage.json"
    for _ in range(100):  # the camera process may still be finishing the file
        if index.exists():
            break
        time.sleep(0.2)
    times = np.array(json.loads(index.read_text()))
    if not len(times):
        raise RuntimeError("no footage was recorded")
    demo = Demo(read(args.folder), Settings())
    footage = cv2.VideoCapture(str(args.folder / "footage.mp4"))
    args.out.mkdir(exist_ok=True)
    path = args.out / f"demo-{args.folder.name}.mp4"
    unfinished = path.with_name(f"unfinished-{path.name}")
    video = cv2.VideoWriter(str(unfinished), cv2.CAP_FFMPEG, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))  # 12x smaller than H264 here
    position, picture = -1, None
    for scene, (_, a, b) in enumerate(demo.scenes):
        for t in np.arange(max(a, times[0]), b, args.speed / FPS):  # nothing before the first picture
            wanted = int(np.searchsorted(times, t, "right")) - 1
            while position < wanted:
                ok, newer = footage.read()
                position += 1
                picture = newer if ok else picture
            video.write(cv2.cvtColor(np.asarray(demo.frame(scene, float(t), picture, args.speed)), cv2.COLOR_RGB2BGR))
    video.release()
    unfinished.replace(path)  # only a complete video gets the final name
    if args.open:
        os.startfile(path)


if __name__ == "__main__":
    main()
