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

## Close-up footage: use the stock model next to ours

Our models were trained only on aerial data. On ground-level photos (240 COCO val images) they find
about 2% of close-up people and almost no trucks, while the stock YOLO11n finds 95% of close people.
For footage that can contain both, run the two together: the stock model (80 classes) looks at the
full view, ours (person, truck, building) looks at the full view and every `--grid` tile, and the
boxes are merged.

```bash
venv/bin/python detect.py --model models/stock_640x480 --also models/ours_n_640x480 --grid 2 --max-fps 2 --show
```

| Person recall at conf 0.25 | Stock only | Stock + `ours_n` | Stock + `ours_s` | Ours alone (`n` / `s`) |
|---|---|---|---|---|
| Ground level, close (>25% of image height) | 0.95 | 0.94 | 0.94 | 0.02 / 0.02 |
| Ground level, mid (8-25%) | 0.76 | 0.65 | 0.65 | 0.16 / 0.22 |
| Ground level, far (3-8%) | 0.53 | 0.31 | 0.40 | 0.23 / 0.34 |
| Aerial, far (3-8%) | 0.32 | 0.57 | 0.68 | 0.57 / 0.68 |
| Aerial, tiny (<3%) | 0.01 | 0.18 | 0.26 | 0.18 / 0.26 |

(All at 640x480, `--grid 2`. "Stock only" is the stock model run with tiles as well; in the combined
mode it sees the full view only, which is why mid and far ground-level people drop. Running the stock
model on the tiles too would keep them but costs about twice as much.)

Cost, measured on a Mac with 2 threads over 30 aerial images, `--grid 2` (the Pi will be slower,
ratios matter):

| Setup | ms per frame | CPU seconds per frame | Peak RAM |
|---|---|---|---|
| stock alone, no grid | 24 | 0.05 | 145 MB |
| `ours_n` alone | 110 | 0.19 | 141 MB |
| stock + `ours_n` | 138 | 0.24 | 185 MB |
| `ours_s` alone | 332 | 0.62 | 207 MB |
| stock + `ours_s` | 392 | 0.71 | 249 MB |

The second model adds about 45 MB of RAM and one extra full-view pass (about 25 ms here).

## Models (`models/`)

| Folder | Size | Notes |
|---|---|---|
| `ours_n_320x256`, `ours_n_416x320`, `ours_n_640x480` | 5 MB | YOLO11n, fast |
| `ours_s_320x256`, `ours_s_416x320`, `ours_s_640x480` | 18 MB | YOLO11s, more accurate, about 2.3x slower |
| `stock_416x320`, `stock_640x480` | 5 MB | stock COCO YOLO11n (80 classes, no building), for `--also` and for comparison |

PyTorch checkpoints and ONNX exports are in `weights/`.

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
