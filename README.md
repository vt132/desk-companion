# Desk companion

A Windows tray app that uses your webcam to work out whether you're still at your desk. The vision models run locally, on the NPU if your laptop has one.

![Demo](demo/desk-companion-demo.gif)

Windows locks on a timer. Set it short and it locks while you're reading. Set it long and the laptop sits open while you're out getting coffee. I wanted something that takes a look first, and a good reason to use my laptop's NPU.

When there's been no input for 10 seconds, the camera turns on and takes about 3 looks per second. If you're there, nothing happens. If the chair stays empty until you've been idle for 60 seconds, a 10-second countdown starts, and then the app decides you've left.

**It doesn't lock your PC yet.** It's still being tested, so all it does for now is turn its icon purple when it would have locked. Keep Windows' own lock timer on. I'll add locking once it gets this right for a while.

## How it works

Each look runs through a short pipeline:

1. **YOLOX-s** (640×640) finds people in the picture.
2. A small **ByteTrack-style tracker** follows them from look to look. The largest person in view just after your last input is taken to be you.
3. **Motion** inside each box is measured over the last 20 seconds. Anything that varies by 2.5% or more is a person.
4. Something motionless is either you reading or your jacket on the chair. **DINOv2-small** turns it into an embedding, which is compared with samples of you by cosine similarity.
5. The look becomes a vote: `here`, `unconfirmed`, `unknown`, `gone` or `object`.

A state machine collects the votes. It takes at least 80% "nobody" votes over 30 seconds to start the countdown, and the same again during it. When the app can't tell, it votes `unknown`, which never leads to a lock. Once you've clearly been there for 2 minutes, the camera only comes on for 4 looks every 20 seconds.

The tray app and the camera run in separate processes. If the camera or a driver hangs, the tray app kills that process and starts a new one.

[docs/how-it-works.md](docs/how-it-works.md) has the full state table, the measurements and the reasons behind the design.

## Hardware

You need Windows 11, Python 3.12 and a webcam. The app tries the NPU first, then Intel integrated graphics, then the CPU. Each one has to load both models and pass a short test before it's used, and if a driver crashes, the app moves on to the next.

This is what I get on a Core Ultra 7 265HX:

| Runs on | Time per look | Looks per second |
|---|---|---|
| NPU | 41 ms | 3 |
| Integrated graphics | 43 ms | 3 |
| CPU, 4 threads | 142 ms | 2 |

On slower hardware the app takes fewer looks, down to 1 per second, and adjusts its voting to match. The CPU is capped at 2 to keep heat and battery use down.

Intel Core chips from the 11th to the 14th generation have no NPU, so they use integrated graphics, or the CPU on models without any. AMD processors use the CPU. I've only been able to run it on my own laptop, so if you try it on something else, I'd like to hear what `check.py` says.

## Install

Clone or download the project, open PowerShell in the folder and run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install openvino==2026.5.1 opencv-python numpy pillow
pip install -r requirements.txt

mkdir models -Force
curl.exe -L -o models\yolox_s.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
curl.exe -L -o models\dinov2_small.onnx https://huggingface.co/onnx-community/dinov2-small/resolve/main/onnx/model.onnx

python check.py
pythonw app.py
```

`check.py` lists the devices OpenVINO finds, times the models on each one and tries your cameras. It saves no pictures. The first run compiles the models, which can take a minute.

## Use

Right-click the little person in the tray, choose **Learn me**, and use your laptop normally for 20 seconds. Move around a bit and make sure you're alone in view. This collects up to 20 embeddings of you, kept in memory only. Do it once a day, and again after a restart or a change of clothes.

| Icon | State |
|---|---|
| Green | You're here |
| Blue | No input, camera is looking |
| Yellow | Not sure you're there |
| Red | Nobody there, counting down |
| Purple | Away, it would have locked |
| Grey | Paused, locked, or it can't tell |

The menu also shows what the models run on, or what went wrong if they can't.

## Privacy

Everything runs on your laptop, and nothing is sent anywhere. The camera is off while you type, and each picture is dropped from memory after it's been checked.

In normal use the app keeps no log of when you're at your desk. Logs are only saved in test mode, or if you turn on `save_logs`. They hold numbers such as times, box positions and scores, and are deleted after 30 days. Errors are written to a file in both modes.

Pictures are only saved during a recording that you start from the menu. Recordings are normal, unencrypted files, and the app deletes them after 3 days. Demo videos stay in `demo` until you delete them.

OpenVINO, the library that runs the models, normally sends Intel a usage report through Google Analytics each time it's loaded. This app switches that off, and [a test](tests/test_privacy.py) checks that it stays off.

The camera sees your colleagues too, so check with them before using it in an office.

## Known problems

- Someone in the background can pass for you, because there's no minimum size for a person yet.
- A jacket on your chair counts as you until it's been still for about 20 seconds.
- Similarity to your samples drops overnight, from 0.84 to between 0.60 and 0.73 in my case. The limit is 0.62, so if you skip **Learn me** and sit very still, the app may think you've left.
- In a dark room without an infrared camera, it never decides you've left. The detector can miss people in the dark, so an empty picture counts as `unknown`.

## Settings

They're all in [config.toml](config.toml), with a comment next to each one. Restart the app after a change. The ones you're most likely to want:

| Setting | Default | What it does |
|---|---|---|
| `lock_idle` | 60 | Seconds without input before it may decide you're gone |
| `settled_every` | 20 | Seconds between checks while you sit still. Raise it if the camera light blinks too often |
| `device` | `auto` | Set to `NPU`, `GPU` or `CPU` to force one |
| `save_logs` | `false` | Save logs in normal use too, to see how well it does over a few days |
| `camera` | `auto` | The normal camera, or infrared when it's dark. Set to `colour` or `infrared` to force one |

## Debugging

Run `pythonw app.py --test` for much shorter timers and logs in `data\test`. With logs on, the menu gets three more items: **That was wrong** and **It missed me leaving** mark mistakes, and **Today's report** sums up the day.

**Debug recording** in the menu saves every look with its picture and numbers, and **Stop and show** turns that into an annotated video. **Start demo** also films you, for a video you can show people.

You can run the current code on an old recording, on any device:

```powershell
python replay.py data\test\debug\<recording> --test --device CPU
```

Errors end up in `app.log` and `watcher-errors.log`, in `data` or `data\test`. If the icon is missing, it's probably behind the little arrow in the taskbar.

## Development

```powershell
python -m unittest discover -s tests
python report.py 2026-01-31 --test
```

The tests need no camera or NPU. `engine.py` and `decision.py` make no Windows calls and get the time passed in, so the tests can simulate an hour at the desk in moments.

`start.bat` and `start-test.bat` are shortcuts with my own Python path in them, so change that before you use them.

## Thanks to

[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX), [DINOv2](https://github.com/facebookresearch/dinov2), [ByteTrack](https://github.com/ifzhang/ByteTrack), [OpenVINO](https://github.com/openvinotoolkit/openvino), [PyWinRT](https://github.com/pywinrt/pywinrt) and [pystray](https://github.com/moses-palmer/pystray).

## Licence

[MIT](LICENSE)
