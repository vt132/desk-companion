"""Shows what this PC would run on, how fast, and whether its cameras work. Saves no pictures and sends nothing.

Run: python check.py [--no-camera]
The first run compiles the models and can take a minute. The camera light comes on for a moment.
"""
import argparse
import asyncio
import os
import platform
import time

import no_telemetry  # noqa: F401  before openvino, which reports its use otherwise
import openvino as ov
from winrt.windows.media.capture.frames import MediaFrameSourceGroup, MediaFrameSourceKind

import hardware
import watcher
from settings import load


def check_hardware(limit):
    """Tries every device, also those that wouldn't be needed. Returns the one the app would choose."""
    core, best = ov.Core(), None
    order = hardware.KINDS
    for device, name, usable in sorted(hardware.describe(core), key=lambda d: order.index(k) if (k := d[0].split(".")[0]) in order else 9):
        if not usable:
            print(f"  {device:6s} {name}: not used")
            continue
        start = time.perf_counter()
        try:
            found = hardware.choose(core, lambda d: watcher.Models(device=d), device, limit=limit)
        except hardware.HardwareError as error:
            print(f"  {device:6s} {name}: FAILED - {error}")
            continue
        print(f"  {device:6s} {name}: {1000 * found.seconds:.0f} ms per look, {found.pace:g} looks per second"
              f" (ready after {time.perf_counter() - start:.0f} s)")
        best = best or found
    return best


async def check_camera(kind, group, info, models):
    camera = watcher.Camera(kind)
    try:
        await camera.open_source(group, info)
        end, picture = time.monotonic() + 6, None
        ready = time.monotonic() + watcher.WARMUP[kind]
        while time.monotonic() < end and (picture is None or time.monotonic() < ready):
            newest = camera.picture()
            picture = picture if newest is None else newest
            await asyncio.sleep(0.03)
        if picture is None:
            return "opened, but sent no pictures"
        people = models.people(picture) if models else []
        seen = f", best person score {people[0][1]:.2f}" if people else ", nobody seen"
        return f"works, {picture.shape[1]}x{picture.shape[0]}, brightness {picture.mean():.0f}" + (seen if models else "")
    except Exception as error:
        return f"FAILED - {hardware.first_line(error)}"
    finally:
        await camera.close()


async def check_cameras(models, use):
    count = 0
    kinds = {MediaFrameSourceKind.COLOR: "colour", MediaFrameSourceKind.INFRARED: "infrared"}
    for group in await MediaFrameSourceGroup.find_all_async():
        for info in group.source_infos:
            if info.source_kind not in kinds:
                continue
            count += 1
            kind = kinds[info.source_kind]
            formats = sorted({d.subtype for d in info.video_profile_media_description})
            result = await check_camera(kind, group, info, models) if use else "not opened"
            print(f"  {group.display_name} ({kind}, {'/'.join(formats) or 'format unknown'}): {result}")
    if not count:
        print("  none found. Is camera access allowed in Settings > Privacy & security > Camera?")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-camera", action="store_true", help="only list the cameras")
    args = parser.parse_args()
    settings = load()
    print(f"Windows {platform.version()}, {os.cpu_count()} processor threads, OpenVINO {ov.__version__.split('-')[0]}")
    print("Hardware, best first:")
    try:
        best = check_hardware(settings.looks_per_second)
    except FileNotFoundError as error:
        raise SystemExit(f"  {error}")
    print("Cameras:")
    asyncio.run(check_cameras(best and best.models, not args.no_camera))
    print(f"The app would run on {best.name} at {best.pace:g} looks per second." if best else
          "The app can't run on this PC: no device could run the models.")


if __name__ == "__main__":
    main()
