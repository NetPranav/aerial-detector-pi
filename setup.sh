#!/usr/bin/env bash
# One-time setup on the Pi (64-bit Raspberry Pi OS). Uses ./wheels if present (offline), otherwise pip (internet).
set -e
cd "$(dirname "$0")"
[ "$(uname -m)" = "aarch64" ] || { echo "Needs 64-bit Raspberry Pi OS (uname -m must say aarch64)."; exit 1; }
# --system-site-packages keeps the OS camera library (picamera2) and numpy visible
python3 -m venv --system-site-packages venv
have() { venv/bin/python -c "import $1" >/dev/null 2>&1; }
add() {
  if [ -d wheels ]; then venv/bin/pip install --quiet --no-index --no-deps --find-links wheels "$1"
  else venv/bin/pip install --quiet "$1"; fi
}
have numpy || add numpy
have yaml || add pyyaml
have cv2 || add opencv-python-headless
have ncnn || add ncnn
venv/bin/python -c "import numpy, yaml, cv2, ncnn; print('setup OK | ncnn', ncnn.__version__)"
have picamera2 || echo "WARNING: picamera2 is missing, so the live camera will not work (files and video will)."
echo "Next: venv/bin/python bench.py"
