"""A plain-text summary of one day of logs. Run: python report.py [YYYY-MM-DD] [--test]

--test reads the logs of test mode, the only mode that saves them unless save_logs is on.
"""
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

DATA = Path(__file__).resolve().parent / "data"


def read(day, data=DATA):
    path = Path(data) / f"events-{day}.jsonl"
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except ValueError:
            pass  # a line cut short by a crash or power loss
    return events


def duration(seconds):
    m, s = divmod(round(seconds), 60)
    h, m = divmod(m, 60)
    return f"{h} h {m} min" if h else f"{m} min {s} s" if m else f"{s} s"


def build(day, events):
    named = lambda name: [e for e in events if e["event"] == name]
    lines = [f"Desk companion, {day}", ""]
    if not events:
        return "\n".join(lines + ["Nothing logged."])
    locks, marks = named("would_lock"), named("marked")
    wrong = sum(m["kind"] == "wrong" for m in marks)
    missed = sum(m["kind"] == "missed" for m in marks)
    quick = sum(e["likely_false_alarm"] for e in named("returned"))
    lines += [f"Would have locked:          {len(locks)}",
              f"  back within seconds:      {quick} (probably false alarms)",
              f"  you marked as wrong:      {wrong}",
              f"You marked as missed:       {missed}",
              f"Countdowns cancelled:       {len(named('countdown_cancelled'))}"]
    unseen = [e["seconds_since_seen"] for e in locks if e.get("seconds_since_seen") is not None]
    if unseen:
        lines.append(f"Last sighting to decision:  {min(unseen):.0f}-{max(unseen):.0f} s (goal: 90 s or less)")
    camera = sum(e["seconds"] for e in named("camera"))
    infrared = sum(e["seconds"] for e in named("camera") if e.get("kind", "infrared") == "infrared")
    lines += [f"Camera on:                  {duration(camera)} (infrared {duration(infrared)})",
              f"Camera problems:            {len(named('camera_problem'))}", ""]

    votes, problems, matches = Counter(), Counter(), {"you": [], "other": []}
    for e in named("looks"):
        votes.update(e["votes"])
        problems.update(e.get("problems", {}))
        for who in matches:
            if f"match_{who}" in e:
                matches[who].append(e[f"match_{who}"])
    total = sum(votes.values())
    if total:
        lines.append(f"Looks: {total}")
        lines += [f"  {name:12s} {n:6d}  {100 * n / total:3.0f}%" for name, n in votes.most_common()]
        lines += [f"  unclear because {why}: {n}" for why, n in problems.most_common()]
    for who, label in (("you", "You"), ("other", "Someone else")):
        if matches[who]:
            n = sum(m["n"] for m in matches[who])
            mean = sum(m["mean"] * m["n"] for m in matches[who]) / n
            lines.append(f"Match score, {label}: mean {mean:.2f}, range {min(m['min'] for m in matches[who]):.2f}"
                         f" to {max(m['max'] for m in matches[who]):.2f} ({n} looks)")
    if locks:
        lines += ["", "Each decision:"]
        for e in locks:
            how = {"edge": "walked out of the frame", "vanished": "vanished mid-frame"}.get(e.get("exit"), "not seen leaving")
            how += ", something was left on the chair" if e.get("object_left") else ""
            lines.append(f"  {e['time'][11:19]}  {how}, {100 * e['gone_share']:.0f}% of looks said gone")
    return "\n".join(lines)


if __name__ == "__main__":
    test = "--test" in sys.argv
    chosen = next((a for a in sys.argv[1:] if a != "--test"), date.today().isoformat())
    print(build(chosen, read(chosen, DATA / "test" if test else DATA)))
