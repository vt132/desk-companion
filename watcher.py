"""Camera worker: a separate process that opens the camera and runs the NPU models.

Reads commands on stdin (on, off, record <folder>, record, quit) and writes one JSON message per line on stdout.
It exits when stdin closes, so it can never outlive the tray app.
Images stay in memory unless a debug recording is running.
"""
import asyncio
import json
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
from winrt.windows.media.capture import (MediaCapture, MediaCaptureInitializationSettings, MediaCaptureMemoryPreference,
                                         MediaCaptureSharingMode, StreamingCaptureMode)
from winrt.windows.media.capture.frames import (MediaFrameReaderStartStatus, MediaFrameSourceGroup,
                                                MediaFrameSourceKind)
from winrt.windows.graphics.imaging import BitmapPixelFormat
from winrt.windows.storage.streams import Buffer

from camera_choice import CameraChoice
from motion import Motion

ROOT = Path(__file__).resolve().parent
WARMUP = {"colour": 0.7, "infrared": 1.5}  # seconds before the exposure is stable
MAX_PEOPLE = 3
WIDTH = 640    # pictures are shrunk to this


def send(**message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def as_grey(picture):
    return picture if picture.ndim == 2 else cv2.cvtColor(picture, cv2.COLOR_BGR2GRAY)


def as_colour(picture):
    return picture if picture.ndim == 3 else cv2.cvtColor(picture, cv2.COLOR_GRAY2BGR)


# ---------------------------------------------------------------- models
class Models:
    def __init__(self, detector="yolox_s.onnx", size=640, device="NPU"):
        self.SIZE = size
        core = ov.Core()
        core.set_property({"CACHE_DIR": str(ROOT / "data" / "npu_cache")})
        self.detector = self._load(core, detector, [1, 3, size, size], device)
        self.embedder = self._load(core, "dinov2_small.onnx", [1, 3, 224, 224], device)
        cells, strides = [], []
        for k in (8, 16, 32):
            n = self.SIZE // k
            cells.append(np.stack(np.meshgrid(np.arange(n), np.arange(n)), -1).reshape(-1, 2))
            strides.append(np.full((n * n, 1), k))
        self.cells, self.strides = np.concatenate(cells), np.concatenate(strides)

    @staticmethod
    def _load(core, name, shape, device):
        model = core.read_model(ROOT / "models" / name)
        model.reshape(shape)
        return core.compile_model(model, device, {"PERFORMANCE_HINT": "LATENCY"}).create_infer_request()

    def people(self, picture, floor=0.1):
        """[(box as frame fractions, score)] for a grey or BGR picture, best first."""
        h, w = picture.shape[:2]
        scale = self.SIZE / max(h, w)
        nw, nh = round(w * scale), round(h * scale)
        square = np.full((self.SIZE, self.SIZE, 3), 114, np.uint8)
        square[:nh, :nw] = as_colour(cv2.resize(picture, (nw, nh), interpolation=cv2.INTER_AREA))
        self.detector.infer([square.transpose(2, 0, 1)[None].astype(np.float32)])
        out = self.detector.get_output_tensor(0).data[0]
        score = out[:, 4] * out[:, 5]  # objectness x person
        keep = np.flatnonzero(score >= floor)
        if keep.size == 0:
            return []
        centre = (out[keep, :2] + self.cells[keep]) * self.strides[keep]
        size = np.exp(out[keep, 2:4]) * self.strides[keep]
        x0y0 = np.clip((centre - size / 2) / (nw, nh), 0, 1)
        x1y1 = np.clip((centre + size / 2) / (nw, nh), 0, 1)
        boxes, scores = np.concatenate([x0y0, x1y1 - x0y0], 1), score[keep]
        best = np.array(cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), floor, 0.5)).flatten()[:MAX_PEOPLE]
        return [([round(float(v), 4) for v in boxes[i]], round(float(scores[i]), 3)) for i in best]

    def embed(self, picture, box):
        h, w = picture.shape[:2]
        x, y, bw, bh = box
        crop = picture[int(y * h):int(np.ceil((y + bh) * h)), int(x * w):int(np.ceil((x + bw) * w))]
        if min(crop.shape[:2]) < 16:
            return None
        rgb = as_colour(cv2.resize(crop, (224, 224)))[..., ::-1].astype(np.float32) / 255
        rgb = (rgb - (0.485, 0.456, 0.406)) / (0.229, 0.224, 0.225)
        self.embedder.infer([rgb.transpose(2, 0, 1)[None].astype(np.float32)])
        v = self.embedder.get_output_tensor(0).data[0, 0]
        return [round(float(x), 4) for x in v / np.linalg.norm(v)]


# ---------------------------------------------------------------- camera
class Camera:
    """The normal ('colour') or the infrared camera, opened read-only so other apps can use it too."""

    def __init__(self, kind):
        self.kind = kind
        self.capture = self.reader = None

    async def open(self):
        groups = await MediaFrameSourceGroup.find_all_async()
        wanted = MediaFrameSourceKind.INFRARED if self.kind == "infrared" else MediaFrameSourceKind.COLOR
        group = next((g for g in groups if len(g.source_infos) == 1 and g.source_infos[0].source_kind == wanted), None)
        if group is None:
            raise RuntimeError(f"no {self.kind} camera found")
        settings = MediaCaptureInitializationSettings()
        settings.source_group = group
        settings.sharing_mode = MediaCaptureSharingMode.SHARED_READ_ONLY
        settings.memory_preference = MediaCaptureMemoryPreference.CPU
        settings.streaming_capture_mode = StreamingCaptureMode.VIDEO
        self.capture = MediaCapture()
        await self.capture.initialize_async(settings)
        source = self.capture.frame_sources[group.source_infos[0].id]
        self.reader = await self.capture.create_frame_reader_async(source)
        status = await self.reader.start_async()
        if status != MediaFrameReaderStartStatus.SUCCESS:
            raise RuntimeError(f"camera did not start: {status.name}")

    def picture(self):
        """The newest picture: grey for infrared, BGR for colour. None if there is no usable one right now."""
        frame = self.reader.try_acquire_latest_frame()
        if frame is None:
            return None
        try:
            video = frame.video_media_frame
            if self.kind == "infrared" and not video.infrared_media_frame.is_illuminated:
                return None  # the IR light is on for every other frame only
            bitmap = video.software_bitmap
            if bitmap is None:
                return None
            w, h = bitmap.pixel_width, bitmap.pixel_height
            layout = bitmap.bitmap_pixel_format
            if layout not in (BitmapPixelFormat.GRAY8, BitmapPixelFormat.NV12):
                raise RuntimeError(f"unexpected picture format {layout.name}")
            rows = h if layout == BitmapPixelFormat.GRAY8 else h * 3 // 2
            buffer = Buffer(w * rows)
            bitmap.copy_to_buffer(buffer)
            bitmap.close()
            pixels = np.frombuffer(bytes(buffer), np.uint8)[:w * rows].reshape(rows, w)
            if layout == BitmapPixelFormat.NV12:
                pixels = cv2.cvtColor(pixels, cv2.COLOR_YUV2BGR_NV12)
            if w > WIDTH:
                pixels = cv2.resize(pixels, (WIDTH, round(h * WIDTH / w)), interpolation=cv2.INTER_AREA)
            return pixels
        finally:
            frame.close()

    async def close(self):
        try:
            if self.reader:
                await self.reader.stop_async()
                self.reader.close()
        finally:
            if self.capture:
                self.capture.close()
            self.capture = self.reader = None


def problem(grey, previous):
    """Why this frame can't be trusted, or None."""
    if grey.mean() < 3 or grey.std() < 3:
        return "dark or covered"
    if grey.mean() > 235:
        return "overexposed"
    if previous is not None and np.array_equal(grey, previous):
        return "frozen"
    return None


def save(folder, number, picture):
    name = f"{number:06d}.jpg"
    (folder / name).write_bytes(cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tobytes())
    return name


# ---------------------------------------------------------------- main loop
async def main(looks_per_second=3.0, still_window=20.0, camera_mode="auto", dark_below=45.0):
    commands = queue.Queue()

    def read():
        for line in sys.stdin:
            commands.put(line.strip())
        commands.put("quit")

    threading.Thread(target=read, daemon=True).start()
    models, choice = Models(), CameraChoice(camera_mode, dark_below)
    motions = {"colour": Motion(still_window), "infrared": Motion(still_window)}
    send(type="ready")
    camera, next_look, previous, last_picture = None, 0.0, None, 0.0
    folder = None  # where a debug recording goes

    async def start():
        nonlocal camera, next_look, previous, last_picture
        kind = choice.pick(time.monotonic())
        camera, previous = Camera(kind), None
        try:
            await camera.open()
        except Exception as error:
            await camera.close()
            if not choice.failed(time.monotonic(), kind):
                raise
            send(type="note", message=f"{kind} camera failed: {error}")
            camera = Camera(choice.pick(time.monotonic()))
            await camera.open()
        last_picture = time.monotonic()
        next_look = last_picture + WARMUP[camera.kind]
        send(type="camera", on=True, kind=camera.kind)

    async def stop():
        nonlocal camera
        await camera.close()
        camera = None

    try:
        while True:
            command = None
            while not commands.empty():
                latest = commands.get()
                if latest == "quit":
                    return
                if latest.startswith("record"):
                    folder = Path(latest[7:]) if latest[7:] else None
                else:
                    command = latest
            if command == "on" and camera is None:
                await start()
            elif command == "off" and camera is not None:
                await stop()
                send(type="camera", on=False)
            if camera is None:
                await asyncio.sleep(0.1)
                continue
            now = time.monotonic()
            if now < next_look:
                await asyncio.sleep(min(0.05, next_look - now))
                continue
            picture = camera.picture()
            if picture is None:
                if now - last_picture > 5:
                    kind = camera.kind
                    if not choice.failed(now, kind):
                        raise RuntimeError(f"{kind} camera stopped sending pictures")
                    send(type="note", message=f"{kind} camera stopped sending pictures")
                    await stop()
                    await start()
                await asyncio.sleep(0.02)
                continue
            last_picture = now
            next_look = max(next_look + 1 / looks_per_second, now)
            grey = as_grey(picture)
            if choice.too_dark(now, camera.kind, grey.mean()):
                send(type="note", message=f"too dark for the normal camera (brightness {grey.mean():.0f})")
                await stop()
                await start()
                continue
            why, previous = problem(grey, previous), grey
            common = {"camera": camera.kind, "brightness": round(float(grey.mean()), 1),
                      "frame": save(folder, len(list(folder.glob("*.jpg"))), picture) if folder else None}
            if why:
                send(type="look", clear=False, why=why, **common)
                continue
            people, motion = models.people(picture), motions[camera.kind]
            motion.add(now, grey)
            send(type="look", clear=True, people=people, **common,
                 motion=[motion.of(box) for box, _ in people], moving=[motion.of(box, 3) for box, _ in people],
                 embeddings=[models.embed(picture, box) if score >= 0.5 else None for box, score in people])
    finally:
        if camera is not None:
            await camera.close()


if __name__ == "__main__":
    try:
        values = sys.argv[1:]
        asyncio.run(main(float(values[0]), float(values[1]), values[2], float(values[3])) if values else main())
    except Exception as error:
        send(type="error", message=f"{type(error).__name__}: {error}")
        raise
