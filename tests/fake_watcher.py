"""Stands in for watcher.py. The first argument chooses how it misbehaves."""
import json
import queue
import sys
import threading
import time

mode, commands = sys.argv[1], queue.Queue()
skipped = sys.argv[sys.argv.index("--skip") + 1:] if "--skip" in sys.argv else []


def read():
    for line in sys.stdin:
        commands.put(line.strip())
    commands.put("quit")


def send(**message):
    print(json.dumps(message), flush=True)


threading.Thread(target=read, daemon=True).start()
if mode == "never_ready":
    time.sleep(60)
device = "CPU" if "NPU" in skipped else "NPU"
if mode == "bad_driver" and device == "NPU":  # takes the process down while loading
    send(type="trying", device=device)
    sys.exit(3)
if mode == "nothing_works":
    send(type="trying", device=device)
    send(type="error", message="nothing here can run the models", hardware=True)
    sys.exit(1)
if mode in ("bad_driver", "dies_later"):
    send(type="trying", device=device)
    send(type="ready", device=device, name=f"Fake {device}", ms=50, pace=2.0)
else:
    send(type="ready")
on = False
while True:
    try:
        command = commands.get(timeout=0.05)
    except queue.Empty:
        command = None
    if command == "quit":
        break
    if command == "on":
        if mode == "error":
            send(type="error", message="RuntimeError: camera in use")
            sys.exit(1)
        if mode == "crash":
            sys.exit(3)
        if mode == "dies_later" and device == "NPU":
            sys.exit(3)
        on = True
        send(type="camera", on=True)
    if command == "off" and mode != "wont_close":
        on = False
        send(type="camera", on=False)
    if on and mode != "hang":
        print("not json", flush=True)
        send(type="look", clear=True, people=[], embeddings=[])
