#!/usr/bin/env python3
"""Side-by-side accuracy of several models on labelled images, split by object size (how close it is).

    python3 tools/compare.py DATA_DIR --truth coco|visdrone --models DIR[,DIR...]   (A+B = pair) --grids 1,2

DATA_DIR has images/ and labels/ (YOLO format). Uses the same code as the Pi (pi/detect.py).
Size buckets are the object's height as a share of the image height. Recall is at conf 0.25.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "pi"))
from detect import Detector, Pair, detect_frame  # noqa: E402

TRUTHS = {"coco": {0: "person", 7: "truck"}, "visdrone": {0: "person", 1: "person", 5: "truck"}}
BUCKETS = [("<3% tiny", 0, .03), ("3-8% far", .03, .08), ("8-25% mid", .08, .25), (">25% close", .25, 9)]


def iou(box, others):
    lt, rb = np.maximum(box[:2], others[:, :2]), np.minimum(box[2:], others[:, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=1)
    return inter / (np.prod(box[2:] - box[:2]) + np.prod(others[:, 2:] - others[:, :2], axis=1) - inter + 1e-9)


def run(det, images, truth_ids, n):
    classes = ("person", "truck")
    rec = {c: {"hits": [], "gt": []} for c in classes}  # hits: (conf, ok); gt: (height share, found at .25)
    for path in images:
        img = cv2.imread(str(path)); h, w = img.shape[:2]
        gt = {c: [] for c in classes}
        for line in (path.parent.parent / "labels" / f"{path.stem}.txt").read_text().split("\n"):
            v = line.split()
            if len(v) >= 5 and truth_ids.get(int(v[0])):
                cx, cy, bw, bh = (float(t) for t in v[1:5])
                gt[truth_ids[int(v[0])]].append(((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h))
        found = detect_frame(det, cv2.cvtColor(img, cv2.COLOR_BGR2RGB), n)
        for c in classes:
            boxes = np.array(gt[c], np.float32).reshape(-1, 4)
            matched = np.zeros(len(boxes))  # confidence of the detection that claimed each object
            for _, p, *box in sorted((f for f in found if det.names[f[0]] == c), key=lambda f: -f[1]):
                ov = iou(np.array(box, np.float32), boxes) * (matched == 0) if len(boxes) else np.zeros(0)
                ok = bool(ov.size) and ov.max() >= 0.5
                if ok:
                    matched[ov.argmax()] = p
                rec[c]["hits"].append((p, ok))
            for b, m in zip(boxes, matched):
                rec[c]["gt"].append(((b[3] - b[1]) / h, m >= 0.25))
    return rec


def report(name, rec):
    for c, r in rec.items():
        rows = sorted(r["hits"], reverse=True)
        total = len(r["gt"])
        if not total:
            continue
        tp = np.cumsum([x[1] for x in rows]) if rows else np.zeros(0)
        prec = tp / np.arange(1, len(rows) + 1) if rows else tp
        recall = tp / total
        env = np.maximum.accumulate(prec[::-1])[::-1] if rows else prec
        ap = float(np.sum(np.diff(np.concatenate([[0], recall])) * env)) if rows else 0.0
        conf = np.array([x[0] for x in rows])
        k = int((conf >= 0.25).sum())
        p25 = f"{prec[k - 1]:.2f}" if k else "-"
        by = []
        for label, lo, hi in BUCKETS:
            g = [f for hgt, f in r["gt"] if lo <= hgt < hi]
            by.append(f"{label}: {np.mean(g):.2f} (n={len(g)})" if g else f"{label}: - ")
        print(f"{name:28} {c:6} n={total:4d} AP50 {ap:.3f} | conf.25 precision {p25} recall {tp[k - 1] / total if k else 0:.2f} | recall by size: " + "; ".join(by), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data"); ap.add_argument("--truth", required=True, choices=TRUTHS)
    ap.add_argument("--models", required=True); ap.add_argument("--grids", default="1,2")
    a = ap.parse_args()
    images = sorted((Path(a.data) / "images").glob("*.jpg"))
    for m in a.models.split(","):
        # "A+B" = Pair: A on the full view, B on the full view and the tiles
        det = Pair(*(Detector(x, threads=4, conf=0.05) for x in m.split("+"))) if "+" in m else Detector(m, threads=4, conf=0.05)
        for n in (int(g) for g in a.grids.split(",")):
            label = "+".join(Path(x).name for x in m.split("+"))
            report(f"{label} grid{n}", run(det, images, TRUTHS[a.truth], n))


if __name__ == "__main__":
    main()
