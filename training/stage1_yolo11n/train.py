"""Build a 3-class aerial dataset (person, truck, building), train YOLO11n, evaluate, export.

Runs as a Kaggle script kernel (2x T4). For a local dry run:
    SMOKE=1 INPUT_ROOT=/path/to/samples WORK=/path/out python train.py

The sources are only partly labelled (VisDrone has no buildings, the rooftop sets have no
trucks, ...). Merging them directly would teach the model that unlabelled objects are
background, so two teacher models fill the missing classes with pseudo-labels first.

Splits:
  train / val  ground truth + pseudo-labels. val only picks the best checkpoint.
  test         ground truth only, never used for training or selection. All reported numbers.
"""
import json
import os
import random
import shutil
import subprocess
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SMOKE = os.environ.get("SMOKE") == "1"

if not SMOKE:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                           "ultralytics==8.4.224", "pyyaml", "ncnn", "pnnx==20260526"])
os.environ["WANDB_MODE"] = "disabled"

import cv2
import numpy as np
import yaml

cv2.setNumThreads(0)  # data prep is already parallel; avoids fork deadlocks

INPUT = Path(os.environ.get("INPUT_ROOT", "/kaggle/input"))
WORK = Path(os.environ.get("WORK", "/kaggle/working")).resolve()
DATA = Path(os.environ.get("DATA_DIR", str(WORK / "_data" if SMOKE else "/tmp/aerial_data")))
OUT = WORK / "results"

PERSON, TRUCK, BUILDING = 0, 1, 2
NAMES = {PERSON: "person", TRUCK: "truck", BUILDING: "building"}
# classes that have real ground truth in each source
KNOWN = {
    "visdrone": {PERSON, TRUCK},
    "nacala": {BUILDING},
    "svamitva": {BUILDING},
    "uavid": {PERSON, BUILDING},
    "sdd": {PERSON, BUILDING},
}
PSEUDO_CONF = {PERSON: 0.40, TRUCK: 0.50, BUILDING: 0.35}
IMGSZ = 416
SEED = 0


# --------------------------------------------------------------------------- helpers
def find_dirs(predicate):
    """All directories under INPUT matching predicate(Path). Does not walk into image folders."""
    hits = []
    for root, dirs, _ in os.walk(INPUT):
        for d in dirs:
            p = Path(root) / d
            if predicate(p):
                hits.append(p)
        dirs[:] = [d for d in dirs if d.lower() not in ("images", "labels", "masks", "binarymasks")]
    return sorted(hits)


def images_in(d):
    return sorted(p for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".tif"))


def save_sample(split, source, name, img, boxes):
    """boxes: list of (cls, x1, y1, x2, y2) in pixels of img."""
    h, w = img.shape[:2]
    base = DATA / split / source
    (base / "images").mkdir(parents=True, exist_ok=True)
    (base / "labels").mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(base / "images" / f"{name}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    lines = [f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}"
             for c, x1, y1, x2, y2 in boxes]
    (base / "labels" / f"{name}.txt").write_text("".join(l + "\n" for l in lines))


def tile_windows(w, h, nx, ny, overlap):
    tw = int(round(w / (nx - (nx - 1) * overlap)))
    th = int(round(h / (ny - (ny - 1) * overlap)))
    xs = [0] if nx == 1 else [int(round(i * (w - tw) / (nx - 1))) for i in range(nx)]
    ys = [0] if ny == 1 else [int(round(j * (h - th) / (ny - 1))) for j in range(ny)]
    return [(x, y, min(x + tw, w), min(y + th, h)) for y in ys for x in xs]


def crop_with_boxes(img, boxes, win, min_visible=0.4):
    """Crop and clip boxes. Mostly cut-off objects are painted grey so they are not
    left in the picture as unlabelled 'background'."""
    x0, y0, x1, y1 = win
    tile = img[y0:y1, x0:x1].copy()
    kept, slivers = [], []
    for c, bx1, by1, bx2, by2 in boxes:
        cx1, cy1, cx2, cy2 = max(bx1, x0), max(by1, y0), min(bx2, x1), min(by2, y1)
        if cx2 - cx1 <= 1 or cy2 - cy1 <= 1:
            continue
        visible = (cx2 - cx1) * (cy2 - cy1) / max((bx2 - bx1) * (by2 - by1), 1e-6)
        rel = (c, cx1 - x0, cy1 - y0, cx2 - x0, cy2 - y0)
        (kept if visible >= min_visible else slivers).append(rel)
    for _, sx1, sy1, sx2, sy2 in slivers:
        tile[int(sy1):int(np.ceil(sy2)), int(sx1):int(np.ceil(sx2))] = 114
    return tile, kept


def mask_boxes(mask, cls, min_area, kernel=3):
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, np.ones((kernel, kernel), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    return [(cls, x, y, x + w, y + h) for x, y, w, h, a in stats[1:n]
            if a >= min_area and w >= 4 and h >= 4]


def too_merged(building_boxes, w, h, limit=0.6):
    """Segmentation masks fuse touching buildings. A box over most of a tile is not a
    usable detection label, so the whole tile is skipped."""
    return any((x2 - x1) * (y2 - y1) > limit * w * h for _, x1, y1, x2, y2 in building_boxes)


def resize_max(img, boxes, max_side):
    s = max_side / max(img.shape[:2])
    if s >= 1:
        return img, boxes
    img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return img, [(c, x1 * s, y1 * s, x2 * s, y2 * s) for c, x1, y1, x2, y2 in boxes]


def save_vehicles(split, source, name, vehicles, win):
    """Non-target vehicles, normalised to the crop. Never trained on; only used to reject
    building pseudo-labels that sit on a bus or van."""
    x0, y0, x1, y1 = win
    w, h = x1 - x0, y1 - y0
    lines = []
    for bx1, by1, bx2, by2 in vehicles:
        cx1, cy1, cx2, cy2 = max(bx1, x0) - x0, max(by1, y0) - y0, min(bx2, x1) - x0, min(by2, y1) - y0
        if cx2 > cx1 and cy2 > cy1:
            lines.append(f"{cx1 / w:.6f} {cy1 / h:.6f} {cx2 / w:.6f} {cy2 / h:.6f}\n")
    base = DATA / split / source / "vehicles"
    base.mkdir(parents=True, exist_ok=True)
    (base / f"{name}.txt").write_text("".join(lines))


# --------------------------------------------------------------------------- converters
def do_visdrone(job):
    img_path, split, tiled, source = job
    img = cv2.imread(str(img_path))
    if img is None:
        return
    h, w = img.shape[:2]
    lab = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
    remap = {0: PERSON, 1: PERSON, 5: TRUCK}  # pedestrian, people, truck
    boxes, vehicles = [], []
    for line in lab.read_text().split("\n") if lab.exists() else []:
        v = line.split()
        if len(v) < 5:
            continue
        raw = int(v[0])
        cx, cy, bw, bh = (float(t) for t in v[1:5])
        xyxy = ((cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h)
        if raw in remap:
            boxes.append((remap[raw], *xyxy))
        elif raw in (2, 3, 4, 6, 7, 8, 9):  # bicycle, car, van, tricycles, bus, motor
            vehicles.append(xyxy)
    if tiled and w >= 900:
        for i, win in enumerate(tile_windows(w, h, 2, 2, 0.15)):
            tile, kept = crop_with_boxes(img, boxes, win)
            tile, kept = resize_max(tile, kept, 960)
            save_sample(split, source, f"{img_path.stem}_{i}", tile, kept)
            save_vehicles(split, source, f"{img_path.stem}_{i}", vehicles, win)
    else:
        save_vehicles(split, source, img_path.stem, vehicles, (0, 0, w, h))
        img, boxes = resize_max(img, boxes, 1600)
        save_sample(split, source, img_path.stem, img, boxes)


def do_nacala(job):
    img_path, split = job
    img = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
    if img is None:
        return
    h, w = img.shape[:2]
    lab = img_path.parent.parent / "labels" / (img_path.stem + ".txt")
    boxes = []
    for line in lab.read_text().split("\n") if lab.exists() else []:
        v = line.split()
        if len(v) < 7:  # class + at least 3 polygon points
            continue
        pts = np.array(v[1:], dtype=float)[: (len(v) - 1) // 2 * 2].reshape(-1, 2) * (w, h)
        (x1, y1), (x2, y2) = pts.min(0), pts.max(0)
        if x2 - x1 >= 6 and y2 - y1 >= 6:
            boxes.append((BUILDING, x1, y1, x2, y2))
    save_sample(split, "nacala", img_path.stem, img, boxes)


def do_svamitva(job):
    img_path, split = job
    img = cv2.imread(str(img_path))
    mask = cv2.imread(str(img_path.parent.parent / "BinaryMasks" / img_path.name), 0)
    if img is None or mask is None:
        return
    h, w = img.shape[:2]
    boxes = mask_boxes(mask > 127, BUILDING, min_area=0.0008 * w * h, kernel=5)
    if boxes and not too_merged(boxes, w, h):
        save_sample(split, "svamitva", img_path.stem, img, boxes)


def do_uavid(job):
    img_path, split = job
    img = cv2.imread(str(img_path))
    lab = cv2.imread(str(img_path.parent.parent / "Labels" / img_path.name))
    if img is None or lab is None:
        return
    lab = cv2.cvtColor(lab, cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    seq = img_path.parent.parent.name
    for i, (x0, y0, x1, y1) in enumerate(tile_windows(w, h, 3, 2, 0.0)):
        t, m = img[y0:y1, x0:x1], lab[y0:y1, x0:x1]
        tw, th = x1 - x0, y1 - y0
        bld = mask_boxes(np.all(m == (128, 0, 0), axis=2), BUILDING, min_area=0.002 * tw * th, kernel=7)
        if too_merged(bld, tw, th):
            continue
        ppl = mask_boxes(np.all(m == (64, 64, 0), axis=2), PERSON, min_area=60)
        t, boxes = resize_max(t, bld + ppl, 960)
        save_sample(split, "uavid", f"{seq}_{img_path.stem}_{i}", t, boxes)


def do_sdd(job):
    img_path, mask_path, split = job
    img = cv2.imread(str(img_path))
    lab = cv2.imread(str(mask_path))
    if img is None or lab is None:
        return
    size = (2400, 1600)
    img = cv2.resize(img, size, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(cv2.resize(lab, size, interpolation=cv2.INTER_NEAREST), cv2.COLOR_BGR2RGB)
    for i, (x0, y0, x1, y1) in enumerate(tile_windows(*size, 2, 2, 0.0)):
        t, m = img[y0:y1, x0:x1], lab[y0:y1, x0:x1]
        tw, th = x1 - x0, y1 - y0
        built = np.zeros(m.shape[:2], bool)
        for rgb in ((70, 70, 70), (102, 102, 156), (254, 228, 12), (254, 148, 12)):  # roof wall window door
            built |= np.all(m == rgb, axis=2)
        bld = mask_boxes(built, BUILDING, min_area=0.004 * tw * th, kernel=7)
        if too_merged(bld, tw, th):
            continue
        ppl = mask_boxes(np.all(m == (255, 22, 96), axis=2), PERSON, min_area=150)
        t, boxes = resize_max(t, bld + ppl, 960)
        save_sample(split, "sdd", f"{img_path.stem}_{i}", t, boxes)


def run_jobs(fn, jobs, label):
    print(f"[data] {label}: {len(jobs)} source images", flush=True)
    with ProcessPoolExecutor(max_workers=os.cpu_count()) as ex:
        list(ex.map(fn, jobs, chunksize=4))


def sample(items, n):
    items = list(items)
    random.Random(SEED).shuffle(items)
    return items[:n]


def build_dataset():
    cap = (lambda n: min(n, 8)) if SMOKE else (lambda n: n)
    big = 10 ** 9

    # VisDrone: train/val for learning, test-dev held out
    for key, split, tiled, source in (("train", "train", True, "visdrone"), ("val", "val", True, "visdrone"),
                                      ("test-dev", "test", False, "visdrone"),
                                      ("test-dev", "test", True, "visdrone_tiled")):
        d = find_dirs(lambda p: p.name == f"VisDrone2019-DET-{key}" and (p / "images").is_dir())
        assert d, f"VisDrone {key} not found"
        run_jobs(do_visdrone, [(p, split, tiled, source) for p in sample(images_in(d[0] / "images"), cap(big))],
                 f"VisDrone {key}{' tiled' if tiled else ''}")

    # Nacala rooftops: drop spatially-unrelated empties down to a modest share
    root = find_dirs(lambda p: p.name == "yolo_dataset")
    assert root, "Nacala not found"
    tr = images_in(root[0] / "train" / "images")
    lab_dir = root[0] / "train" / "labels"
    pos = [p for p in tr if (lab_dir / f"{p.stem}.txt").exists() and (lab_dir / f"{p.stem}.txt").stat().st_size > 0]
    neg = sorted(set(tr) - set(pos))
    jobs = [(p, "train") for p in sample(pos, cap(4500)) + sample(neg, cap(700))]
    vdir = next((root[0] / n for n in ("valid", "val") if (root[0] / n).is_dir()), None)
    if vdir:
        held = sample(images_in(vdir / "images"), cap(1400))
    else:  # no validation folder: hold out from the unused training images
        used = {p for p, _ in jobs}
        held = sample([p for p in tr if p not in used], cap(1400))
    jobs += [(p, "val") for p in held[: len(held) // 3]] + [(p, "test") for p in held[len(held) // 3:]]
    run_jobs(do_nacala, jobs, "Nacala")

    # SVAMITVA (Indian village drone survey): patches > 482 are augmented copies, skip them
    d = find_dirs(lambda p: p.name == "FilteredData")
    assert d, "SVAMITVA not found"
    jobs = []
    for p in images_in(d[0] / "Images"):
        n = int(p.stem.split("_")[-1])
        if n <= 482:
            # contiguous id blocks, so neighbouring patches rarely straddle splits
            jobs.append((p, "train" if n <= 360 else "val" if n <= 405 else "test"))
    run_jobs(do_svamitva, jobs[:: max(1, len(jobs) // 8)] if SMOKE else jobs, "SVAMITVA")

    # UAVid: official val sequences are split into selection (16-20) and test (36, 37)
    seqs = find_dirs(lambda p: p.name.startswith("seq") and (p / "Labels").is_dir() and (p / "Images").is_dir())
    assert seqs, "UAVid not found"
    jobs = []
    for s in seqs:
        is_val = "uavid_val" in str(s)
        split = ("test" if int(s.name[3:]) >= 36 else "val") if is_val else "train"
        jobs += [(p, split) for p in images_in(s / "Images")]
    run_jobs(do_uavid, sample(jobs, cap(big)), "UAVid")

    # TU Graz Semantic Drone Dataset: nadir people
    o = find_dirs(lambda p: p.name == "original_images")
    m = find_dirs(lambda p: p.name == "RGB_color_image_masks" and any(p.glob("*.png")))
    assert o and m, "Semantic Drone Dataset not found"
    jobs = []
    for p in images_in(o[0]):
        mp = m[0] / f"{p.stem}.png"
        if mp.exists():
            k = int(p.stem) % 20
            jobs.append((p, mp, "val" if k == 0 else "test" if k == 1 else "train"))
    run_jobs(do_sdd, sample(jobs, cap(big)), "Semantic Drone")


def listing(split, sources, repeat_truck=False):
    out = []
    for s in sources:
        for p in sorted((DATA / split / s / "images").glob("*.jpg")):
            out.append(str(p))
            if repeat_truck:  # trucks are the rarest class: show those tiles twice
                lab = (DATA / split / s / "labels" / f"{p.stem}.txt").read_text()
                if any(l.startswith(f"{TRUCK} ") for l in lab.split("\n")):
                    out.append(str(p))
    return out


def write_yaml(name, train, val):
    (DATA / "lists").mkdir(parents=True, exist_ok=True)
    assert train and val, f"empty split for {name}"
    (DATA / "lists" / f"{name}_train.txt").write_text("\n".join(train) + "\n")
    (DATA / "lists" / f"{name}_val.txt").write_text("\n".join(val) + "\n")
    y = DATA / "lists" / f"{name}.yaml"
    y.write_text(yaml.safe_dump({"path": str(DATA), "train": f"lists/{name}_train.txt",
                                 "val": f"lists/{name}_val.txt", "names": NAMES}))
    return str(y)


# --------------------------------------------------------------------------- training
def devices():
    import torch
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        return list(range(n)) if n > 1 else 0, n
    return "cpu", 1


def train(name, weights, data, hours, epochs, per_gpu_batch, **extra):
    from ultralytics import YOLO
    dev, n = devices()
    kw = dict(data=data, imgsz=IMGSZ, device=dev, batch=per_gpu_batch * n, project=str(WORK / "runs"),
              name=name, exist_ok=True, seed=SEED, workers=4, plots=not SMOKE, cos_lr=True,
              close_mosaic=10, scale=0.5, degrees=10.0, **extra)
    if SMOKE:
        kw.update(epochs=1, batch=4, workers=0)
    else:
        kw.update(epochs=epochs, time=hours)
    model = YOLO(weights)
    model.train(**kw)
    best = Path(model.trainer.best)
    weights_path = str(best if best.exists() else model.trainer.last)
    del model
    free_gpu()
    return weights_path


def free_gpu():
    import gc

    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def check_teacher(weights):
    """Stop if a teacher failed to learn: its pseudo-labels would poison every source."""
    rows = (Path(weights).parent.parent / "results.csv").read_text().strip().split("\n")
    col = [c.strip() for c in rows[0].split(",")].index("metrics/mAP50(B)")
    best = max(float(r.split(",")[col]) for r in rows[1:])
    print(f"[teacher] {weights}: best val mAP50 {best:.3f}", flush=True)
    assert SMOKE or best >= 0.15, f"teacher too weak (mAP50 {best:.3f}) to pseudo-label with"
    return round(best, 3)


def conflicts(cls, box, others):
    """True if a pseudo box (xyxy) clashes with an object already known to be something else.
    others: array of xyxy boxes belonging to other classes."""
    if not len(others):
        return False
    lt, rb = np.maximum(others[:, :2], box[:2]), np.minimum(others[:, 2:], box[2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=1)
    area = max((box[2] - box[0]) * (box[3] - box[1]), 1e-9)
    iou = inter / (area + np.prod(others[:, 2:] - others[:, :2], axis=1) - inter + 1e-9)
    if (iou > 0.3).any():
        return True
    # a "truck" inside a roof, or a "building" inside a bus. People may legitimately
    # overlap a large building box, so they are judged on IoU alone.
    return cls != PERSON and bool((inter / area > 0.7).any())


def known_boxes(path):
    """Ground-truth boxes of an image as (classes, xyxy), plus non-target vehicle boxes."""
    base = Path(path).parent.parent
    rows = [l.split() for l in (base / "labels" / f"{Path(path).stem}.txt").read_text().split("\n") if l]
    cls = np.array([int(r[0]) for r in rows], int)
    xywh = np.array([r[1:5] for r in rows], float).reshape(-1, 4)
    gt = np.hstack([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2])
    veh_file = base / "vehicles" / f"{Path(path).stem}.txt"
    veh = [l.split() for l in veh_file.read_text().split("\n") if l] if veh_file.exists() else []
    return cls, gt, np.array(veh, float).reshape(-1, 4)


def pseudo_label(weights, images, wanted):
    """Append teacher detections for classes the image's source has no ground truth for."""
    from ultralytics import YOLO
    todo = [p for p in images if wanted & (set(NAMES) - KNOWN[Path(p).parent.parent.name])]
    todo = sorted(set(todo))
    model, added, rejected = YOLO(weights), defaultdict(int), defaultdict(int)
    dev, _ = devices()
    for i in range(0, len(todo), 64):
        chunk = todo[i:i + 64]
        for path, r in zip(chunk, model.predict(chunk, imgsz=IMGSZ, conf=min(PSEUDO_CONF[c] for c in wanted),
                                                device=0 if dev != "cpu" else "cpu", verbose=False,
                                                batch=len(chunk))):
            source = Path(path).parent.parent.name
            missing = wanted - KNOWN[source]
            gt_cls, gt, vehicles = known_boxes(path)
            lines = []
            for c, conf, box, xyxy in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(),
                                          r.boxes.xywhn.tolist(), r.boxes.xyxyn.cpu().numpy()):
                c = int(c)
                if c not in missing or conf < PSEUDO_CONF[c]:
                    continue
                others = gt[gt_cls != c]
                if c == BUILDING:
                    others = np.vstack([others, vehicles])
                if conflicts(c, xyxy, others):
                    rejected[(source, NAMES[c])] += 1
                    continue
                lines.append(f"{c} " + " ".join(f"{v:.6f}" for v in box) + "\n")
                added[(source, NAMES[c])] += 1
            if lines:
                lab = Path(path).parent.parent / "labels" / (Path(path).stem + ".txt")
                with lab.open("a") as f:
                    f.writelines(lines)
    summary = {kind: {f"{s}/{c}": n for (s, c), n in sorted(d.items())}
               for kind, d in (("added", added), ("rejected_conflicts", rejected))}
    print("[pseudo]", summary, flush=True)
    return summary


# --------------------------------------------------------------------------- evaluation
def evaluate(weights, imgsz):
    from ultralytics import YOLO
    model, res = YOLO(weights), {}
    dev, _ = devices()
    for source in ("visdrone", "visdrone_tiled", "nacala", "svamitva", "uavid", "sdd"):
        files = listing("test", [source])
        if not files:
            continue
        y = write_yaml(f"test_{source}", files, files)
        m = model.val(data=y, imgsz=imgsz, device=0 if dev != "cpu" else "cpu", verbose=False,
                      plots=False, project=str(WORK / "runs"), name="eval", exist_ok=True,
                      workers=0 if SMOKE else 4, batch=4 if SMOKE else 32)
        known = KNOWN["visdrone" if source.startswith("visdrone") else source]
        rows = {}
        for i, c in enumerate(m.box.ap_class_index):
            if int(c) in known:  # predictions for unlabelled classes cannot be scored
                p, r, ap50, ap = m.box.class_result(i)
                rows[NAMES[int(c)]] = {"precision": round(float(p), 3), "recall": round(float(r), 3),
                                       "mAP50": round(float(ap50), 3), "mAP50-95": round(float(ap), 3)}
        res[source] = {"images": len(files), "classes": rows}
    return res


def recall_by_size(weights, imgsz, conf=0.25):
    """Share of ground-truth objects found, grouped by their size in network-input pixels."""
    from ultralytics import YOLO
    model = YOLO(weights)
    dev, _ = devices()
    edges = [0, 8, 12, 16, 24, 32, 48, 96, 10 ** 6]
    hit, tot = defaultdict(int), defaultdict(int)
    files = listing("test", ["visdrone", "visdrone_tiled", "nacala", "svamitva"])
    for i in range(0, len(files), 32):
        chunk = files[i:i + 32]
        for path, r in zip(chunk, model.predict(chunk, imgsz=imgsz, conf=conf, verbose=False,
                                                device=0 if dev != "cpu" else "cpu", batch=len(chunk))):
            h, w = r.orig_shape
            pred = r.boxes.xyxy.cpu().numpy()
            pcls = r.boxes.cls.cpu().numpy().astype(int)
            used = np.zeros(len(pred), bool)
            lab = Path(path).parent.parent / "labels" / (Path(path).stem + ".txt")
            for line in lab.read_text().split("\n"):
                v = line.split()
                if not v:
                    continue
                c, cx, cy, bw, bh = int(v[0]), *(float(t) for t in v[1:5])
                g = np.array([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
                size = (bw * w * bh * h) ** 0.5 * imgsz / max(w, h)
                b = next(k for k in range(len(edges) - 1) if edges[k] <= size < edges[k + 1])
                tot[(c, b)] += 1
                if len(pred):
                    lt, rb = np.maximum(pred[:, :2], g[:2]), np.minimum(pred[:, 2:], g[2:])
                    inter = np.prod(np.clip(rb - lt, 0, None), axis=1)
                    iou = inter / (np.prod(pred[:, 2:] - pred[:, :2], axis=1)
                                   + (g[2] - g[0]) * (g[3] - g[1]) - inter + 1e-9)
                    iou[(pcls != c) | used] = 0
                    j = int(iou.argmax())
                    if iou[j] >= 0.5:
                        used[j] = True
                        hit[(c, b)] += 1
    out = {}
    for c, name in NAMES.items():
        out[name] = {f"{edges[b]}-{edges[b + 1]}px" if edges[b + 1] < 10 ** 6 else f"{edges[b]}px+":
                     {"recall": round(hit[(c, b)] / tot[(c, b)], 3), "objects": tot[(c, b)]}
                     for b in range(len(edges) - 1) if tot[(c, b)]}
    return out


def export(weights):
    from ultralytics import YOLO
    dest = OUT / "export"
    dest.mkdir(parents=True, exist_ok=True)
    done = []
    sizes = [(320, 416)] if SMOKE else [(256, 320), (320, 416), (480, 640)]
    for h, w in sizes:  # camera aspect is 4:3, so no compute is wasted on letterbox bars
        p = Path(YOLO(weights).export(format="ncnn", imgsz=[h, w], quantize=16, device="cpu"))
        target = dest / f"ncnn_{w}x{h}"
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(p, target)
        shutil.rmtree(p)
        done.append(target.name)
    try:
        p = Path(YOLO(weights).export(format="onnx", imgsz=[320, 416], device="cpu", simplify=True))
        shutil.move(str(p), dest / "model_416x320.onnx")
        done.append("model_416x320.onnx")
    except Exception as e:  # ONNX is a convenience copy; NCNN is the deployment format
        print("[export] onnx failed:", e)
    return done


def main():
    random.seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(DATA, ignore_errors=True)
    build_dataset()
    building_sources = ["nacala", "svamitva", "uavid", "sdd"]
    all_sources = ["visdrone"] + building_sources
    counts = {f"{sp}/{s}": len(listing(sp, [s])) for sp in ("train", "val", "test")
              for s in all_sources + ["visdrone_tiled"] if listing(sp, [s])}
    print("[data] images per split:", counts, flush=True)

    # teachers learn only from real ground truth
    y_pt = write_yaml("teacher_pt", listing("train", ["visdrone"], repeat_truck=True), listing("val", ["visdrone"]))
    t_pt = train("teacher_pt", "yolo11s.pt", y_pt, hours=1.3, epochs=60, per_gpu_batch=32)
    y_b = write_yaml("teacher_b", listing("train", building_sources), listing("val", building_sources))
    t_b = train("teacher_b", "yolo11s.pt", y_b, hours=0.8, epochs=60, per_gpu_batch=32, classes=[BUILDING])

    teacher_map = {"person_truck": check_teacher(t_pt), "building": check_teacher(t_b)}

    images = listing("train", all_sources) + listing("val", all_sources)
    pseudo = {"from_person_truck_teacher": pseudo_label(t_pt, images, {PERSON, TRUCK}),
              "from_building_teacher": pseudo_label(t_b, images, {BUILDING})}
    free_gpu()
    for c in DATA.rglob("*.cache"):
        c.unlink()

    y_all = write_yaml("student", listing("train", all_sources, repeat_truck=True), listing("val", all_sources))
    best = train("student", "yolo11n.pt", y_all, hours=5.0, epochs=150, per_gpu_batch=64)
    shutil.copy(best, OUT / "best.pt")

    report = {"classes": NAMES, "images": counts, "pseudo_labels": pseudo,
              "teacher_val_mAP50": teacher_map, "test": {}}

    def dump():
        (OUT / "metrics.json").write_text(json.dumps(report, indent=2))

    dump()
    exported = export(str(OUT / "best.pt"))  # export before the long evaluation, so it cannot be lost
    report["exported"] = exported
    dump()
    for size in ([416] if SMOKE else [320, 416, 640]):
        report["test"][str(size)] = evaluate(str(OUT / "best.pt"), size)
        dump()
    report["recall_by_object_size_at_416_conf0.25"] = recall_by_size(str(OUT / "best.pt"), IMGSZ)
    dump()

    # a few annotated test frames for eyeballing
    from ultralytics import YOLO
    shots = []
    for s in ("visdrone_tiled", "nacala", "svamitva", "uavid", "sdd"):
        shots += sample(listing("test", [s]), 3)
    (OUT / "samples").mkdir(exist_ok=True)
    for p, r in zip(shots, YOLO(str(OUT / "best.pt")).predict(shots, imgsz=IMGSZ, conf=0.25, verbose=False,
                                                              device="cpu")):
        cv2.imwrite(str(OUT / "samples" / f"{Path(p).parent.parent.name}_{Path(p).stem}.jpg"), r.plot())

    if not SMOKE:
        shutil.rmtree(WORK / "runs" / "eval", ignore_errors=True)
    print(json.dumps(report, indent=2))
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
