# How it works

For anyone changing the code or deciding whether to trust it. For using the app, see the [README](../README.md).

## From picture to decision

The camera takes up to 3 looks per second while it is on. Each look goes through these steps:

| Step | Question | How | File |
|---|---|---|---|
| 1. Detect | Is there something person-shaped? | YOLOX-s, about 15 ms on the NPU | `watcher.py` |
| 2. Follow | Is it the same one as before? | ByteTrack-style matching of boxes | `tracker.py` |
| 3. Movement | Is it completely still? | Brightness changes inside the box over the last 20 s | `motion.py` |
| 4. Likeness | If it's still: you, or an object? | DINOv2-small, about 10 ms on the NPU, compared with your samples | `identity.py` |
| 5. Vote | What does this look say? | One of the five votes below | `engine.py` |
| 6. Decide | Has it been long enough to be sure? | Votes over 30 s, then a countdown | `decision.py` |

One look never decides anything. Before the app decides it would lock, there must be 60 seconds without input, at least 80% "nobody" votes in the last 30 seconds, and the same again during a 10-second countdown.

### Votes

| Vote | Meaning | Counts as |
|---|---|---|
| `here` | The person who was there when you stopped typing is still there | Somebody |
| `unconfirmed` | Someone is there, maybe not you | Somebody |
| `unknown` | Can't tell | Neither |
| `gone` | Clear view, nobody there | Nobody |
| `object` | Person-shaped, but still and unlike you, such as a jacket | Nobody |

In the dark, a normal camera that shows nobody also gives `unknown`, because the detector can miss people there.

When in doubt it votes `unknown`, which never leads to a lock. This is on purpose: a false lock while you're reading is more annoying than a missed one.

### Who counts as "you"

"You" is the largest person seen in the first 15 seconds after your last input, followed from then on. **Likeness is only used for things that don't move.** Someone who moves in your seat counts as a person whatever they look like. This app does not verify who you are, and it is not a security feature.

### States

| State | Camera | Leaves when |
|---|---|---|
| `ACTIVE` | Off | 10 s without input → `WATCHING` |
| `WATCHING` | On | Nobody there → `COUNTDOWN`; clearly there for 2 min → `SETTLED`; can't tell for 1 min → `BLIND` |
| `SETTLED` | 4 looks every 20 s | A check doesn't find you → `CHECKING` |
| `CHECKING` | On | You're found → `WATCHING`; nobody there → `COUNTDOWN`; can't tell for 1 min → `BLIND` |
| `COUNTDOWN` | On | Still nobody after 10 s → `would_lock`, `AWAY`; someone seen, or not sure any more → `CHECKING` |
| `AWAY` | Off | Input |
| `BLIND` | A short check after 1 min, then less often, at most every 5 min | Someone is seen → `WATCHING`; nobody there → `CHECKING` |
| `PAUSED`, `LOCKED` | Off | You resume, or unlock Windows |

Any input returns it to `ACTIVE`, except from `PAUSED` and `LOCKED`.

## Learning what you look like

Only used to tell you from an object when something is motionless.

- **Learn me** collects 20 seconds of pictures, drops near-copies and keeps up to 20 as numbers, in memory only. It refuses if you hardly moved, weren't clearly in view, or someone else was there.
- Likeness is the average similarity to the 3 closest samples, averaged over 3 seconds. 0.62 or more is you, below 0.58 is an object, and in between it can't tell.
- Normal use never changes the samples. If you come back twice in a row looking unlike them, the app asks for a new **Learn me**, and until then treats still, unfamiliar things as "can't tell".
- The two cameras have separate samples, because their pictures don't compare well. Learn me only teaches the camera that is in use.

`identity_legacy.py` is the earlier version, which collected samples by itself. It learned a jacket as you twice, so it is off by default. Its known mistakes are listed at the top of the file.

## Hardware

`hardware.py` tries the NPU, then Intel integrated graphics, then the CPU. Separate graphics cards are never chosen by `auto`.

- **Test before use.** A device must load both models, give finite and plausible numbers for two made-up pictures, and give different embeddings for them. Otherwise the next one is tried.
- **Crashes.** A driver can take the whole camera process down. The process reports which device it is about to try, so after a crash the tray app starts it again without that one. A device that worked at first is left out after 3 crashes in a row. When nothing is left, it starts again from the top.
- **Pace.** The time per look decides the number of looks per second: at most 60% of the time is spent computing (up to 90% to keep 1 look per second), between 1 and 3 looks, and at most 2 on the CPU. A device that needs more than 0.9 s per look is rejected.
- **Slowing down.** The pace follows the speed of the last 15 looks, so a hot or busy laptop gets fewer looks. The menu says so when a look takes more than 1.6 s.
- **Voting.** All rules that count looks scale with the pace. Before this, anything below 1.5 looks per second silently never got as far as `would_lock`.

Time and processor use on a Core Ultra 7 265HX (2026-12-28). The likeness step is included, although it only runs when someone is in view:

| Device | Time per look | Processor time per look |
|---|---|---|
| NPU | 41 ms | 10 ms |
| Integrated graphics | 43 ms | 32 ms |
| CPU, 4 threads | 142 ms | 391 ms |

Detection scores differed by at most 0.007 between the devices.

## Processes and cameras

- `app.py` is the tray icon and the main loop, about 35 MB. `worker.py` starts and supervises `watcher.py`, a separate process with the camera and the models, about 270 MB and 4% of one processor core.
- The camera process ends when the tray app does, so the camera can't be left on. It is also closed 60 seconds after the camera was last needed, and restarted if it hangs.
- The normal camera is the default. After 3 dark looks it uses the infrared camera for 10 minutes, and for 1 minute if the normal one fails. Without a working infrared camera it stays on the normal one, and tries infrared again after 10 minutes.
- Windows converts the normal camera's pictures to NV12. If it can't, the app reads YUY2, BGRA, RGBA and greyscale itself.
- The camera is opened in shared mode, so other apps can use it at the same time.

## Data and privacy

Logs are only written when `save_logs` is true. It is false in `config.toml` and true in `config-test.toml` (`pythonw app.py --test`).

| Log | Holds | Kept |
|---|---|---|
| `events-<day>.jsonl` | States and decisions | 30 days (`keep_logs_days`) |
| `trace-<day>.jsonl` | Numbers of every look | 7 days |

With logs off, no events or per-look numbers go to disk. The menu hides **That was wrong**, **It missed me leaving** and **Today's report**, which need the log. The icon still turns purple when the app would have locked.

`app.log` and `watcher-errors.log` record errors in either mode. Test mode keeps all its files in `data\test`, normal mode in `data`.

Recordings are only made when you start one from the menu, and are deleted after 3 days (`keep_debug_days`). They are ordinary unencrypted files, readable by anything running under your account. Demo videos in `demo` stay until you delete them. Old logs and recordings of both modes are cleaned up at start and once a day.

The app has no network code of its own. OpenVINO sends a usage report to Google Analytics whenever it is imported: event name, OpenVINO version, operating system, a random ID per user account and a usage count. `no_telemetry.py` sets `OPENVINO_TELEMETRY_OPTOUT=1` before OpenVINO is loaded, and `tests/test_privacy.py` checks that no report goes out.

The app does not lock anything yet, so keep Windows' own lock timer on.

## Files

| File | Contents |
|---|---|
| `app.py` | Tray, main loop, logs, recordings, start with Windows |
| `worker.py`, `watcher.py` | Camera process and its supervision |
| `hardware.py` | Device and pace |
| `camera_choice.py` | Normal or infrared |
| `engine.py` | Combines the steps into votes; Learn me |
| `decision.py` | Votes over time, states, countdown |
| `tracker.py`, `motion.py`, `identity.py` | Following, movement, likeness |
| `identity_legacy.py` | Self-learning samples, off by default |
| `presence.py` | Time since last input, Windows locked or not |
| `settings.py`, `config*.toml` | Settings |
| `no_telemetry.py` | Switches off OpenVINO's usage report |
| `check.py`, `report.py`, `replay.py` | Tools, see the README |
| `calibrate.py` | Compares detectors in different positions; needs an NPU and the nano and tiny YOLOX models |
| `debug_video.py`, `footage.py`, `demo_video.py` | Recordings and demo videos |

`engine.py` and `decision.py` contain no camera or Windows calls and get the time passed in, so `tests/test_logic.py` can simulate hours at the desk in seconds.

## Why it was built this way

| Choice | Reason |
|---|---|
| NPU first, never a separate graphics card | Runs all day, and leaves the graphics card free for other work |
| YOLOX-s instead of the smaller ones | Clearest gap between "someone" and "empty or jacket": 0.37, against 0.21 for nano and 0.09 for tiny |
| Movement *and* likeness | Neither is enough. Someone reading can be as still as a jacket (0.6% movement), and a person who moves needs no likeness check |
| Fixed samples | With self-learning, one bump against the chair raised a jacket from 46% to 98% "like you" |
| Laptop's own presence sensor not used | A deliberate choice to work with the camera only |

## Measurements

All from one person, one laptop and one desk, on 2026-12-27, unless a date is given. They show that the approach works there, not how well it works in general. The Google Meet and 40-second jacket results come from the version before fixed samples.

| Test | Result |
|---|---|
| Leaving, empty chair (test timers) | Logged about 25 s after the last input |
| Leaving, jacket on the chair (test timers) | Logged after about 40 s when the jacket was taken for a person, 25 s when it wasn't |
| Reading for about a minute without input | No lock |
| Google Meet using the camera at the same time | Worked in both, no lock |
| Fixed samples, taken at six different moments | Five worked: reading 0.64 or more, jacket 0.52 or less. One, taken at a bad moment, scored the reader only 0.42 |
| Fixed samples, the next day (2026-12-28) | You averaged 0.84 on the evening they were taken, and mostly 0.60–0.73 the next day |

## Known problems

1. **People in the background can be taken for you.** On 2026-12-28 at 12:34 the log shows only two small figures in view, about 5% of the picture wide, and one of them counted as you for two minutes. There is no minimum size yet.
2. **Samples get old within a day.** The next-day scores above are close to the 0.62 limit, so sitting very still could lead to a false "would lock". Use Learn me every day.
3. **A bad moment for Learn me gives bad samples**, and the app can't always notice. Sit the way you normally work.
4. **A jacket is only recognised once it has been still for a while**, up to 20 seconds with normal timers. Until then it can count as you.

## Not tested yet

- Any other PC: older Intel, AMD, other webcams. Slow and failing hardware is only simulated
- Real darkness, and whether 45 is the right brightness for switching to infrared
- The current version with a real jacket that is taken for a person
- Teams, another person sitting in your chair, glasses or a hat, other desks and laptops
- Battery use
- A full week of normal use

## Before it may really lock

1. Fix problem 1 and find an answer to problem 2.
2. Set `save_logs = true` in `config.toml`, use it normally for a week, and mark mistakes from the menu.
3. Check the logs: no "would lock" while you were there, and at least 90% of departures noticed within 90 seconds.
4. Only then add locking, with a clear way to cancel it.
