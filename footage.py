"""Films with the normal camera for a demo, until stdin closes. The tray app starts and stops this.

Writes footage.mp4 and, when finished, footage.json with the time of every picture.
"""
import asyncio
import json
import sys
import threading
import time
from pathlib import Path

import cv2

import watcher

FPS = 10


async def main(folder):
    stop = threading.Event()
    threading.Thread(target=lambda: (sys.stdin.read(), stop.set()), daemon=True).start()
    camera, video, times = watcher.Camera("colour"), None, []
    try:
        await camera.open()
        next_picture = time.time()
        while not stop.is_set():
            picture = camera.picture() if time.time() >= next_picture else None
            if picture is None:
                await asyncio.sleep(0.01)
                continue
            if video is None:
                size = (picture.shape[1], picture.shape[0])
                video = cv2.VideoWriter(str(folder / "footage.mp4"), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), FPS, size)
            video.write(picture)
            times.append(round(time.time(), 3))
            next_picture = max(next_picture + 1 / FPS, time.time() - 1 / FPS)
    finally:
        await camera.close()
        if video is not None:
            video.release()
        (folder / "footage.json").write_text(json.dumps(times))


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1])))
