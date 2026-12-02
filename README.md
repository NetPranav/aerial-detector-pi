# aerial-detector-pi

Small detector for **person, truck and building** in aerial video, made for a Raspberry Pi 4B
(8 GB) with Camera Module v2.1. YOLO11 fine-tuned on drone and satellite datasets, exported to NCNN.

## Install on the Pi (64-bit Raspberry Pi OS, internet needed once)

```bash
git clone https://github.com/NetPranav/aerial-detector-pi && cd aerial-detector-pi
bash setup.sh
venv/bin/python bench.py          # speed + camera check on your Pi, writes bench_results.txt
```

## Run

```bash
# live camera, window with boxes (q quits)
venv/bin/python detect.py --model models/ours_n_640x480 --grid 2 --max-fps 2 --show
# images or a folder -> annotated copies in out/
venv/bin/python detect.py --model models/ours_s_640x480 --grid 2 --source PATH --save out
# video file -> out/detections.mp4
venv/bin/python detect.py --model models/ours_n_640x480 --grid 2 --source clip.mp4 --save out
```

`--grid N` also scans an N x N grid of overlapping tiles, which finds small far-away objects.
Cost is about N*N+1 times one pass. See `START_HERE.txt` for all options.

## Models (`models/`)

| Folder | Size | Notes |
|---|---|---|
| `ours_n_320x256`, `ours_n_416x320`, `ours_n_640x480` | 5 MB | YOLO11n, fast |
| `ours_s_320x256`, `ours_s_416x320`, `ours_s_640x480` | 18 MB | YOLO11s, more accurate, about 2.3x slower |

## Measured accuracy

80 VisDrone test images (high altitude, 1164 people, 113 trucks), run with the same code as the Pi,
AP50 at 640x480 with `--grid 2`:

| Model | Person | Truck |
|---|---|---|
| stock YOLO11n (COCO, `--grid 4`, 416) | 0.104 | 0.029 |
| `ours_n_640x480` | 0.281 | 0.242 |
| `ours_s_640x480` | 0.333 | 0.307 |

AP50 is a 0 to 1 score that combines precision and recall at 50% box overlap, not a percentage of
objects found. This test is very hard: most people are a few pixels wide. Buildings score about
0.92 mAP50 on the Nacala test split. Speeds on the Pi were **not measured** when this was written;
run `bench.py`. Full per-dataset numbers: `training/stage*_metrics.json`.

## Training

`training/*/train.py` run as Kaggle script kernels (2x T4). No dataset labels all three classes, so
teacher models pseudo-label the missing classes (see the scripts). `tools/eval_grid.py` reproduces
the table above.

## Licences

Ultralytics YOLO11 is AGPL-3.0. The training datasets include non-commercial licences (VisDrone,
UAVid, TU Graz Semantic Drone, CC BY-NC-SA). Treat the models as research / hackathon use only.
