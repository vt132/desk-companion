"""Stands in for watcher.py. The first argument chooses how it misbehaves."""
import json
import queue
import sys
import threading
import time

mode, commands = sys.argv[1], queue.Queue()


def read():
    for line in sys.stdin:
        commands.put(line.strip())
    commands.put("quit")


def send(**message):
    print(json.dumps(message), flush=True)


threading.Thread(target=read, daemon=True).start()
if mode == "never_ready":
    time.sleep(60)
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
        on = True
        send(type="camera", on=True)
    if command == "off" and mode != "wont_close":
        on = False
        send(type="camera", on=False)
    if on and mode != "hang":
        print("not json", flush=True)
        send(type="look", clear=True, people=[], embeddings=[])
