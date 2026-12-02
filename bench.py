#!/usr/bin/env python3
"""About three minutes on the Pi: speed of every model in models/ at 1, 2 and 4 threads,
then a camera check. Everything printed is also written to bench_results.txt."""
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

from detect import Detector  # sets the OpenMP policy before ncnn loads

import numpy as np

HERE = Path(__file__).resolve().parent
LOG = HERE / "bench_results.txt"


def say(text):
    print(text, flush=True)
    with LOG.open("a") as f:
        f.write(text + "\n")


def command(*args):
    try:
        return subprocess.run(args, capture_output=True, text=True, timeout=10).stdout.strip() or "n/a"
    except (OSError, subprocess.SubprocessError):
        return "n/a"


def temperature():
    try:
        return f"{int(Path('/sys/class/thermal/thermal_zone0/temp').read_text()) / 1000:.0f} C"
    except (OSError, ValueError):
        return "n/a"


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 12.0
    LOG.unlink(missing_ok=True)
    try:
        board = Path("/proc/device-tree/model").read_text().strip("\x00")
    except OSError:
        board = platform.platform()
    say(f"board: {board} | {platform.machine()} | python {platform.python_version()} | cores {os.cpu_count()}")
    say(f"start temperature {temperature()} | throttle flags {command('vcgencmd', 'get_throttled')}")

    frame = np.random.default_rng(0).integers(0, 255, (312, 416, 3), np.uint8)
    models = sorted(d for d in (HERE / "models").iterdir() if (d / "model.ncnn.param").exists())
    say(f"{'model':22}{'threads':>8}{'median ms':>11}{'max det/s':>11}{'CPU at max':>12}{'temp':>7}")
    for model in models:
        for threads in (1, 2, 4):
            det = Detector(model, threads=threads)
            for _ in range(3):
                det(frame)
            times, wall, cpu = [], time.monotonic(), time.process_time()
            while time.monotonic() - wall < seconds or len(times) < 5:
                t0 = time.perf_counter()
                det(frame)
                times.append((time.perf_counter() - t0) * 1000)
            share = 100 * (time.process_time() - cpu) / (time.monotonic() - wall) / os.cpu_count()
            ms = float(np.median(times))
            say(f"{model.name:22}{threads:>8}{ms:>11.0f}{1000 / ms:>11.1f}{share:>11.0f}%{temperature():>7}")

    say(f"end temperature {temperature()} | throttle flags {command('vcgencmd', 'get_throttled')}")
    try:
        from picamera2 import Picamera2
        cam = Picamera2()
        cam.configure(cam.create_video_configuration(main={"size": (416, 312), "format": "BGR888"},
                                                     sensor={"output_size": (1640, 1232), "bit_depth": 10}))
        cam.start()
        time.sleep(1)
        shot = cam.capture_array("main")
        cam.stop()
        say(f"camera OK: {cam.camera_properties.get('Model')} frame {shot.shape}")
    except Exception as e:  # report, never abort: the speed table is already saved
        say(f"camera check failed: {type(e).__name__}: {e}")
    say(f"saved to {LOG}")


if __name__ == "__main__":
    main()
