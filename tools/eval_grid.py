#!/usr/bin/env python3
"""Accuracy of the exact Pi code (pi/detect.py) on labelled VisDrone images, per --grid setting.

    python3 tools/eval_grid.py MODEL_DIR DATA_DIR --grids 1,2,4

DATA_DIR holds images/ and labels/ (original VisDrone class ids in YOLO format).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pi"))
from detect import Detector, detect_grid  # noqa: E402

TRUTH = {0: "person", 1: "person", 5: "truck"}  # pedestrian, people, truck


def iou(box, others):
    lt, rb = np.maximum(box[:2], others[:, :2]), np.minimum(box[2:], others[:, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=1)
    return inter / (np.prod(box[2:] - box[:2]) + np.prod(others[:, 2:] - others[:, :2], axis=1) - inter + 1e-9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("data")
    ap.add_argument("--grids", default="1,2,4")
    args = ap.parse_args()
    det = Detector(args.model, threads=4, conf=0.05)
    classes = [c for c in ("person", "truck") if c in det.names.values()]
    images = sorted((Path(args.data) / "images").glob("*.jpg"))
    assert images, "no images"
    for n in (int(g) for g in args.grids.split(",")):
        hits = {c: [] for c in classes}  # (confidence, is correct)
        total = {c: 0 for c in classes}
        spent = 0.0
        for path in images:
            img = cv2.imread(str(path))
            h, w = img.shape[:2]
            truth = {c: [] for c in classes}
            for line in (path.parent.parent / "labels" / f"{path.stem}.txt").read_text().split("\n"):
                v = line.split()
                if len(v) >= 5 and TRUTH.get(int(v[0])) in truth:
                    cx, cy, bw, bh = (float(t) for t in v[1:5])
                    truth[TRUTH[int(v[0])]].append(((cx - bw / 2) * w, (cy - bh / 2) * h,
                                                    (cx + bw / 2) * w, (cy + bh / 2) * h))
            t0 = time.perf_counter()
            found = detect_grid(det, cv2.cvtColor(img, cv2.COLOR_BGR2RGB), n)
            spent += time.perf_counter() - t0
            for c in classes:
                gt = np.array(truth[c], np.float32).reshape(-1, 4)
                total[c] += len(gt)
                used = np.zeros(len(gt), bool)
                for _, p, *box in sorted((f for f in found if det.names[f[0]] == c), key=lambda f: -f[1]):
                    overlap = iou(np.array(box, np.float32), gt) * ~used if len(gt) else np.zeros(0)
                    ok = bool(overlap.size) and overlap.max() >= 0.5
                    if ok:
                        used[overlap.argmax()] = True
                    hits[c].append((p, ok))
        print(f"\ngrid {n}: {len(images)} images, {1000 * spent / len(images):.0f} ms per image on this machine")
        for c in classes:
            rows = sorted(hits[c], reverse=True)
            conf = np.array([r[0] for r in rows])
            tp = np.cumsum([r[1] for r in rows])
            precision, recall = tp / np.arange(1, len(rows) + 1), tp / max(total[c], 1)
            envelope = np.maximum.accumulate(precision[::-1])[::-1]
            ap50 = float(np.sum(np.diff(np.concatenate([[0], recall])) * envelope)) if rows else 0.0
            text = f"  {c:7} objects {total[c]:5d} | AP50 {ap50:.3f}"
            for t in (0.25, 0.4, 0.6):
                k = int((conf >= t).sum())
                text += (f" | conf {t}: precision {precision[k - 1]:.2f} recall {recall[k - 1]:.2f}" if k
                         else f" | conf {t}: nothing found")
            print(text)


if __name__ == "__main__":
    main()
