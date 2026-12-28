"""OpenVINO must not send its usage report: every module that imports it opts out first."""
import importlib.util
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODULES = ["watcher", "check", "calibrate", "replay", "footage"]

# The recorder replaces urlopen before anything is imported, so nothing is really sent.
RECORDER = """
import sys
import time
import urllib.request

calls = []


def fake_urlopen(*args, **kwargs):
    calls.append(args)
    raise OSError("recorded, not sent")


urllib.request.urlopen = fake_urlopen
{imports}
time.sleep(1.5)
print("CALLS=%d" % len(calls))
"""


def run_recorder(imports, keep_optout):
    env = dict(os.environ)
    if not keep_optout:
        env.pop("OPENVINO_TELEMETRY_OPTOUT", None)
    return subprocess.Popen([sys.executable, "-c", RECORDER.format(imports=imports)],
                            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


def finish(proc):
    out, err = proc.communicate(timeout=60)
    match = re.search(r"CALLS=(\d+)", out)
    return proc.returncode, (int(match.group(1)) if match else None), err


class TestPrivacy(unittest.TestCase):
    def test_modules_send_no_openvino_telemetry(self):
        procs = {name: run_recorder("import " + name, keep_optout=False) for name in MODULES}
        for name, proc in procs.items():
            with self.subTest(module=name):
                code, calls, err = finish(proc)
                self.assertEqual(code, 0, err)
                self.assertIsNotNone(calls, err)
                self.assertEqual(calls, 0)

    def test_control_recorder_catches_openvino_report(self):
        code, calls, err = finish(run_recorder("import openvino", keep_optout=False))
        self.assertEqual(code, 0, err)
        self.assertIsNotNone(calls, err)
        if calls == 0 and (importlib.util.find_spec("openvino_telemetry") is None or "CI" in os.environ):
            self.skipTest("openvino_telemetry is missing or CI is set, so OpenVINO sends nothing here")
        self.assertGreater(calls, 0)

    def test_every_openvino_importer_opts_out_first(self):
        for path in sorted(ROOT.glob("*.py")):
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            openvino = [i for i, line in enumerate(lines) if re.match(r"\s*import openvino\b", line)]
            if not openvino:
                continue
            optout = [i for i, line in enumerate(lines) if line.lstrip().startswith("import no_telemetry")]
            with self.subTest(file=path.name):
                self.assertTrue(optout, "no `import no_telemetry`")
                self.assertLess(optout[0], openvino[0])


if __name__ == "__main__":
    unittest.main()
