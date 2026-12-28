# Desk companion

A small Windows tray app that uses your webcam to notice when you've left your desk.

![Demo](demo/desk-companion-demo.gif)

I wanted something useful to run on my laptop's NPU, and Windows' lock timer always annoyed me. Set it short and it locks while you're reading. Set it long and your laptop sits open while you're out getting coffee. This app takes a look first.

When you stop typing for 10 seconds, the camera turns on and checks if you're still there. If you are, it leaves you alone. If the chair stays empty for about a minute, it decides you're gone.

For now it only writes "would have locked" to a log. I want to see it get this right for a while before I let it lock anything.

## Install

You need Windows 11, Python 3.12, a webcam and an Intel Core Ultra laptop (for the NPU).

Clone or download the project, open PowerShell in the folder and run:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install openvino==2026.5.1 opencv-python numpy pillow
pip install -r requirements.txt

mkdir models -Force
curl.exe -L -o models\yolox_s.onnx https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx
curl.exe -L -o models\dinov2_small.onnx https://huggingface.co/onnx-community/dinov2-small/resolve/main/onnx/model.onnx

pythonw app.py
```

The camera is slow to start the first time, while the models get compiled for your NPU.

If you don't have an NPU, try changing `device="NPU"` to `device="CPU"` in `watcher.py`. I haven't tested the whole app that way.

## Use

Look for the little person in your tray. Right-click it, choose **Learn me**, and use your laptop normally for 20 seconds. Move around a bit and make sure you're the only one in view.

That's it. Do this once a day, and again if you restart the app or change clothes. It helps the app tell you apart from a jacket hanging on your chair.

The icon changes colour as it goes:

- Green: you're here
- Blue: you stopped typing, so it's looking
- Yellow: it's not sure
- Red: nobody's there, counting down
- Purple: you're away, and it would have locked
- Grey: paused, locked, or it can't tell

If it gets something wrong, choose **That was wrong** or **It missed me leaving**. **Today's report** shows how the day went. You can also pause it from the menu or have it start with Windows.

## Privacy

Everything runs on your laptop. The camera is off while you type, and pictures are thrown away right after they're checked. The logs hold only numbers and are deleted after 30 days.

Pictures are saved only when you start a recording from the menu. Recordings are deleted after 3 days. Demo videos stay in the `demo` folder until you delete them.

The camera sees your colleagues too, so check with them before using it in an office.

## Where it still gets things wrong

- Someone in the background can pass for you.
- A jacket on your chair counts as you until it's been still for about 20 seconds.
- If you skip **Learn me** for a day and then sit very still, it may think you've left.

I've tested it on one laptop, at one desk, with one person. It can switch to an infrared camera in the dark, but I haven't tried that in a properly dark room yet.

## Settings

They're all in [config.toml](config.toml), with a comment next to each one. Restart the app after changing them.

If the camera light blinks too often while you read, raise `settled_every`. If you want more time before it decides you're gone, raise `lock_idle`.

## Recording what it sees

This is handy for finding out why it got something wrong, or for showing it to someone.

1. Exit the app and run `pythonw app.py --test`, which uses much shorter timers.
2. Choose **Learn me**.
3. Under **Debug recording**, choose **Start**, or **Start demo** for a video you can show people.
4. Do your thing, then choose **Stop and show**.

You'll be in these videos, so watch them before you share them.

## Something not working?

Check `data\app.log` and `data\watcher-errors.log`. If you can't find the icon, it's probably behind the little arrow in the taskbar.

## Working on the code

[docs/how-it-works.md](docs/how-it-works.md) explains how it decides, what each file does and what I measured along the way.

```powershell
python -m unittest discover -s tests          # no camera or NPU needed
python report.py 2026-01-31                   # summary of one day
python replay.py data\debug\<recording>       # run the current code on an old recording
```

`start.bat` and `start-test.bat` are shortcuts with my own Python path in them, so change that before you use them.

## Thanks to

[YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) for finding people, [DINOv2](https://github.com/facebookresearch/dinov2) for telling them from jackets, [ByteTrack](https://github.com/ifzhang/ByteTrack) for the tracking idea, and [OpenVINO](https://github.com/openvinotoolkit/openvino), [PyWinRT](https://github.com/pywinrt/pywinrt) and [pystray](https://github.com/moses-palmer/pystray) for the rest.

## Licence

[MIT](LICENSE)
