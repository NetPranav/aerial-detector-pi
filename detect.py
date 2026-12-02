#!/usr/bin/env python3
"""Low-footprint person / truck / building detector for Raspberry Pi + Camera Module v2.1.

Needs only ncnn + numpy at run time (OpenCV only for files, --save and --show). Detections
are printed as one JSON object per processed frame on stdout; health lines go to stderr.

    python3 detect.py --model models/ncnn_416x320                       # live camera
    python3 detect.py --model models/ncnn_416x320 --source a.jpg --save out
    python3 detect.py --model models/ncnn_416x320 --source folder/ --grid 4 --save out
    python3 detect.py --model models/ncnn_416x320 --source clip.mp4 --save out --show
    # stock COCO model on the full view + our aerial model on full view and tiles, merged
    python3 detect.py --model models/stock_640x480 --also models/ours_n_640x480 --grid 2 --source a.jpg --save out
"""
import argparse
import ast
import json
import os
import sys
import time
from pathlib import Path

# must be set before ncnn (OpenMP) loads: idle threads sleep instead of spinning
os.environ.setdefault("OMP_WAIT_POLICY", "PASSIVE")

import ncnn
import numpy as np

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
COLOURS = [(0, 220, 255), (255, 120, 0), (80, 220, 60), (200, 80, 255)]  # BGR, by class id


def load_metadata(model_dir):
    """Read input size and class names from the metadata.yaml written at export."""
    import yaml
    meta = yaml.safe_load((model_dir / "metadata.yaml").read_text())
    h, w = meta["imgsz"]
    names = meta["names"]
    if isinstance(names, str):
        names = ast.literal_eval(names)
    return int(h), int(w), {int(k): v for k, v in names.items()}


class Detector:
    def __init__(self, model_dir, threads=2, conf=0.25, iou=0.5, class_conf=None, classes=None):
        model_dir = Path(model_dir)
        self.h, self.w, self.names = load_metadata(model_dir)
        ids = {n: i for i, n in self.names.items()}
        wanted = list(classes or []) + list(class_conf or {})
        unknown = [n for n in wanted if n not in ids]
        if unknown:
            raise SystemExit(f"unknown class {unknown}; this model has {list(ids)}")
        self.conf = np.full(len(self.names), conf, np.float32)
        for name, value in (class_conf or {}).items():
            self.conf[ids[name]] = value
        if classes:  # report only these classes (the model still computes all of them)
            self.conf[[i for i, n in self.names.items() if n not in classes]] = 2.0
        self.iou = iou
        self.net = ncnn.Net()
        self.net.opt.use_vulkan_compute = False
        self.net.opt.num_threads = threads
        self.net.opt.openmp_blocktime = 0
        assert self.net.load_param(str(model_dir / "model.ncnn.param")) == 0, "cannot load .param"
        assert self.net.load_model(str(model_dir / "model.ncnn.bin")) == 0, "cannot load .bin"

    def __call__(self, rgb):
        """rgb: HxWx3 uint8. Returns [(class_id, confidence, x1, y1, x2, y2)] in rgb pixels."""
        fh, fw = rgb.shape[:2]
        scale = min(self.w / fw, self.h / fh)
        nw, nh = int(round(fw * scale)), int(round(fh * scale))
        left, top = (self.w - nw) // 2, (self.h - nh) // 2
        canvas = np.full((self.h, self.w, 3), 114, np.uint8)
        if (nw, nh) == (fw, fh):  # the camera ISP already delivered the right size
            canvas[top:top + nh, left:left + nw] = rgb
        else:
            src = np.ascontiguousarray(rgb)
            resized = ncnn.Mat.from_pixels_resize(src, ncnn.Mat.PixelType.PIXEL_RGB, fw, fh, nw, nh)
            planes = np.array(resized)  # CHW float32, 0-255
            canvas[top:top + nh, left:left + nw] = np.clip(planes + 0.5, 0, 255).astype(np.uint8).transpose(1, 2, 0)
        mat = ncnn.Mat.from_pixels(canvas, ncnn.Mat.PixelType.PIXEL_RGB, self.w, self.h)
        mat.substract_mean_normalize([], [1 / 255.0] * 3)
        with self.net.create_extractor() as ex:
            ex.input("in0", mat)
            ret, out = ex.extract("out0")
            assert ret == 0, "inference failed"
            pred = np.array(out)  # (4 + classes, anchors); boxes are cx, cy, w, h in input pixels

        scores = pred[4:]
        cls = scores.argmax(0)
        conf = scores[cls, np.arange(scores.shape[1])]
        keep = conf >= self.conf[cls]
        if not keep.any():
            return []
        cx, cy, bw, bh = pred[:4, keep]
        cls, conf = cls[keep], conf[keep]
        boxes = np.stack([cx - bw / 2 - left, cy - bh / 2 - top, cx + bw / 2 - left, cy + bh / 2 - top], 1) / scale
        boxes[:, 0::2] = boxes[:, 0::2].clip(0, fw)
        boxes[:, 1::2] = boxes[:, 1::2].clip(0, fh)
        return [(int(cls[i]), float(conf[i]), *map(float, boxes[i])) for i in nms(boxes, conf, cls, self.iou)]


def nms(boxes, conf, cls, iou_limit, max_det=100):
    shifted = boxes + cls[:, None] * 1e5  # classes never suppress each other
    area = np.prod(shifted[:, 2:] - shifted[:, :2], axis=1)
    order, keep = conf.argsort()[::-1][:1000], []
    while order.size and len(keep) < max_det:
        i, rest = order[0], order[1:]
        keep.append(i)
        lt = np.maximum(shifted[i, :2], shifted[rest, :2])
        rb = np.minimum(shifted[i, 2:], shifted[rest, 2:])
        inter = np.prod(np.clip(rb - lt, 0, None), axis=1)
        order = rest[inter / (area[i] + area[rest] - inter + 1e-9) <= iou_limit]
    return keep


# --------------------------------------------------------------------------- long range
def grid_windows(w, h, n, overlap=0.15):
    """n x n overlapping windows (x1, y1, x2, y2) that cover a w x h frame."""
    tw, th = (int(np.ceil(s / (n - (n - 1) * overlap))) for s in (w, h))
    xs, ys = ([round(i * (s - t) / (n - 1)) for i in range(n)] for s, t in ((w, tw), (h, th)))
    return [(x, y, x + tw, y + th) for y in ys for x in xs]


def detect_grid(det, frame, n, edge=2):
    """Full view plus n x n tiles of the same frame, merged. Sees smaller objects, n*n+1 times the work."""
    found = det(frame)
    if n <= 1:
        return found
    h, w = frame.shape[:2]
    for x1, y1, x2, y2 in grid_windows(w, h, n):
        for c, p, a, b, d, e in det(frame[y1:y2, x1:x2]):
            # a box cut off by an inner tile edge is seen whole by the neighbour or by the full view
            if ((a < edge and x1 > 0) or (b < edge and y1 > 0)
                    or (d > x2 - x1 - edge and x2 < w) or (e > y2 - y1 - edge and y2 < h)):
                continue
            found.append((c, p, a + x1, b + y1, d + x1, e + y1))
    if not found:
        return []
    arr = np.array(found, np.float32)
    return [found[i] for i in nms(arr[:, 2:], arr[:, 1], arr[:, 0].astype(int), det.iou, max_det=300)]


class Pair:
    """Two models on one frame, boxes merged. `first` (e.g. the stock COCO model) looks at the full view
    only; `second` (our aerial model) looks at the full view and, with --grid, at every tile. Classes
    with the same name share an id; classes only the second model knows (building) get new ids."""

    def __init__(self, first, second):
        self.first, self.second = first, second
        self.names = dict(first.names)
        ids = {n: i for i, n in self.names.items()}
        self.map = {}
        for i, n in second.names.items():
            if n not in ids:
                ids[n] = max(self.names) + 1
                self.names[ids[n]] = n
            self.map[i] = ids[n]
        self.iou = first.iou
        self.w, self.h = max(first.w, second.w), max(first.h, second.h)

    def grid(self, frame, n):
        found = list(self.first(frame))
        found += [(self.map[c], *r) for c, *r in detect_grid(self.second, frame, n)]
        if not found:
            return []
        arr = np.array(found, np.float32)
        return [found[i] for i in nms(arr[:, 2:], arr[:, 1], arr[:, 0].astype(int), self.iou, max_det=300)]


def detect_frame(det, frame, n):
    """One model or a Pair, optionally with n x n tiles."""
    return det.grid(frame, n) if isinstance(det, Pair) else detect_grid(det, frame, n)


def set_filters(det, class_conf, classes):
    """Per-class confidence and class filter for a model that may lack some of the named classes."""
    ids = {n: i for i, n in det.names.items()}
    for name, value in class_conf.items():
        if name in ids:
            det.conf[ids[name]] = value
    if classes:
        det.conf[[i for i, n in det.names.items() if n not in classes]] = 2.0


def tiles_for(frame, count):
    """Round-robin plan for --tile-scan: full view, then one quadrant at 2x detail, repeat."""
    h, w = frame.shape[:2]
    quads = [(0, 0), (w // 2, 0), (0, h // 2), (w // 2, h // 2)]
    if count % 2 == 0:
        return "full", frame, 0, 0
    q = (count // 2) % 4
    x, y = quads[q]
    return f"quad{q}", frame[y:y + h // 2, x:x + w // 2], x, y


# --------------------------------------------------------------------------- sources
def camera_frames(content_w, content_h, zoom, camera_fps):
    """Yield (None, RGB frame) from the IMX219 (Camera Module v2). The ISP does the resizing."""
    from libcamera import controls
    from picamera2 import Picamera2

    want_w, want_h = content_w * zoom, content_h * zoom
    # both modes keep the full field of view; the full-resolution one is only needed for big grids
    sensor = (1640, 1232) if want_w <= 1700 else (3280, 2464)
    size = (min(want_w, sensor[0]), min(want_h, sensor[1]))
    cam = Picamera2()
    config = cam.create_video_configuration(
        main={"size": size, "format": "BGR888"},  # BGR888 = RGB order in numpy
        sensor={"output_size": sensor, "bit_depth": 10},
        controls={"FrameRate": min(camera_fps, 15.0)},
        buffer_count=3,
    )
    cam.configure(config)
    cam.start()
    cam.set_controls({"AeExposureMode": controls.AeExposureModeEnum.Short})  # less motion blur
    try:
        while True:
            yield None, cam.capture_array("main")[:size[1], :size[0], :3]
    finally:
        cam.stop()


def file_frames(path):
    """Yield (name, RGB frame) from an image, a folder of images or a video file."""
    import cv2
    p = Path(path)
    if p.is_dir() or p.suffix.lower() in IMAGE_EXT:
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT) if p.is_dir() else [p]
        if not files:
            raise SystemExit(f"no images in {path}")
        for f in files:
            frame = cv2.imread(str(f))
            if frame is None:
                print(f"[warn] cannot read {f}, skipped", file=sys.stderr)
                continue
            yield f.name, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return
    video = cv2.VideoCapture(str(p))
    if not video.isOpened():
        raise SystemExit(f"cannot open {path}")
    while True:
        ok, frame = video.read()
        if not ok:
            return
        yield None, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


# --------------------------------------------------------------------------- output
class Output:
    """Draws boxes and writes them to --save (annotated image or video + labels) and/or --show."""

    def __init__(self, save, show, names, fps):
        import cv2
        self.cv2, self.names, self.fps, self.show = cv2, names, fps, show
        self.save = Path(save) if save else None
        self.video = None
        if self.save:
            self.save.mkdir(parents=True, exist_ok=True)

    def __call__(self, name, index, rgb, found, status):
        cv2 = self.cv2
        img = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
        thick = max(1, round(img.shape[1] / 700))
        font = max(0.4, img.shape[1] / 1800)
        for c, p, x1, y1, x2, y2 in found:
            colour = COLOURS[c % len(COLOURS)]
            cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), colour, thick)
            cv2.putText(img, f"{self.names[c]} {p:.2f}", (int(x1), max(10, int(y1) - 3)),
                        cv2.FONT_HERSHEY_SIMPLEX, font, colour, thick, cv2.LINE_AA)
        counts = {}
        for c, *_ in found:
            counts[self.names[c]] = counts.get(self.names[c], 0) + 1
        banner = "  ".join([status] + [f"{k}: {v}" for k, v in sorted(counts.items())])
        for colour, t in (((0, 0, 0), thick * 3), ((255, 255, 255), thick)):
            cv2.putText(img, banner, (8, int(30 * font) + 8), cv2.FONT_HERSHEY_SIMPLEX, font, colour, t, cv2.LINE_AA)
        if self.save and name is not None:  # still images
            cv2.imwrite(str(self.save / name), img)
            h, w = img.shape[:2]
            (self.save / "labels").mkdir(exist_ok=True)
            (self.save / "labels" / f"{Path(name).stem}.txt").write_text("".join(
                f"{c} {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} {(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f} {p:.4f}\n"
                for c, p, x1, y1, x2, y2 in found))
        elif self.save:  # video or camera
            if self.video is None:
                self.video = cv2.VideoWriter(str(self.save / "detections.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                             self.fps, (img.shape[1], img.shape[0]))
                if not self.video.isOpened():
                    raise SystemExit("cannot create the output video")
            self.video.write(img)
        if self.show:
            try:
                view = img if img.shape[1] <= 1280 else cv2.resize(img, (1280, img.shape[0] * 1280 // img.shape[1]))
                cv2.imshow("detector", view)
                if cv2.waitKey(0 if name is not None else 1) & 0xFF == ord("q"):
                    raise KeyboardInterrupt
            except cv2.error as e:  # headless OpenCV or no display: keep detecting
                print(f"[warn] cannot open a window ({str(e).splitlines()[0][:80]}); use --save", file=sys.stderr)
                self.show = False

    def close(self):
        if self.video is not None:
            self.video.release()


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="exported NCNN model directory")
    ap.add_argument("--also", help="second model directory, e.g. our aerial model next to the stock one in --model: "
                                   "--model looks at the full view, --also at the full view and the --grid tiles")
    ap.add_argument("--source", default="camera", help="'camera', an image, a folder of images or a video")
    ap.add_argument("--threads", type=int, default=2, help="CPU cores the detector may use")
    ap.add_argument("--max-fps", type=float, default=4.0, help="camera only: cap on detections per second (0 = no cap)")
    ap.add_argument("--camera-fps", type=float, default=15.0)
    ap.add_argument("--conf", type=float, default=0.25, help="higher = fewer false alarms, more misses")
    ap.add_argument("--class-conf", default="", help="per class, e.g. person=0.2,building=0.35")
    ap.add_argument("--classes", default="", help="report only these, e.g. person,truck")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--nice", type=int, default=10, help="lower priority than flight-critical processes")
    far = ap.add_mutually_exclusive_group()
    far.add_argument("--grid", type=int, default=1,
                     help="long range: also scan N x N tiles of every frame (about N*N+1 times slower per frame)")
    far.add_argument("--tile-scan", action="store_true",
                     help="alternate full view and one 2x-detail quadrant (longer range, same CPU)")
    ap.add_argument("--save", help="folder for annotated images / video")
    ap.add_argument("--show", action="store_true", help="open a live window (q quits)")
    ap.add_argument("--stats-every", type=float, default=10.0, help="seconds between health lines")
    args = ap.parse_args()
    if not 1 <= args.grid <= 8:
        ap.error("--grid must be between 1 and 8")

    if hasattr(os, "nice"):
        os.nice(args.nice)
    class_conf = {k: float(v) for k, v in (p.split("=") for p in args.class_conf.split(",") if p)}
    classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    if args.also:
        if args.tile_scan:
            ap.error("--tile-scan cannot be combined with --also")
        first = Detector(args.model, args.threads, args.conf, args.iou)
        second = Detector(args.also, args.threads, args.conf, args.iou)
        det = Pair(first, second)
        unknown = [n for n in list(classes) + list(class_conf) if n not in det.names.values()]
        if unknown:
            ap.error(f"unknown class {unknown}; the two models have {sorted(det.names.values())}")
        for d in (first, second):
            set_filters(d, class_conf, classes)
    else:
        det = Detector(args.model, args.threads, args.conf, args.iou, class_conf, classes)
    live = args.source == "camera"
    source_fps = args.max_fps or args.camera_fps
    if live:
        # largest 4:3 picture that fits the network input (416x312 inside 416x320)
        scale = min(det.w / 1640, det.h / 1232)
        cw, ch = int(1640 * scale + 1e-6) // 2 * 2, int(1232 * scale + 1e-6) // 2 * 2
        frames = camera_frames(cw, ch, 2 if args.tile_scan else args.grid, args.camera_fps)
    else:
        if not Path(args.source).exists():
            ap.error(f"no such file or folder: {args.source}")
        frames = file_frames(args.source)
        if Path(args.source).is_file() and Path(args.source).suffix.lower() not in IMAGE_EXT:
            import cv2
            source_fps = cv2.VideoCapture(args.source).get(cv2.CAP_PROP_FPS) or 25.0
    output = Output(args.save, args.show, det.names, source_fps) if args.save or args.show else None

    period = 1.0 / args.max_fps if args.max_fps > 0 and live else 0.0
    cores = os.cpu_count()
    stat_wall, stat_cpu, stat_n, stat_ms = time.monotonic(), time.process_time(), 0, 0.0
    count, status = 0, ""
    try:
        while True:
            started, cpu0 = time.monotonic(), time.process_time()
            item = next(frames, None)  # taken after the rate-limit sleep, so it is current
            if item is None:
                break
            name, frame = item
            stamp = time.time()
            region, view, dx, dy = tiles_for(frame, count) if args.tile_scan else ("full", frame, 0, 0)
            t0 = time.perf_counter()
            found = detect_frame(det, view, args.grid)
            ms = (time.perf_counter() - t0) * 1000
            found = [(c, p, x1 + dx, y1 + dy, x2 + dx, y2 + dy) for c, p, x1, y1, x2, y2 in found]
            fh, fw = frame.shape[:2]
            record = {"t": round(stamp, 3), "frame": count, "region": region, "infer_ms": round(ms, 1),
                      # boxes are [x1, y1, x2, y2] as fractions of the full camera view
                      "detections": [{"class": det.names[c], "conf": round(p, 3),
                                      "box": [round(x1 / fw, 4), round(y1 / fh, 4),
                                              round(x2 / fw, 4), round(y2 / fh, 4)]}
                                     for c, p, x1, y1, x2, y2 in found]}
            if name is not None:
                record["file"] = name
            print(json.dumps(record), flush=True)
            if output:
                output(name, count, frame, found, status or f"{ms:.0f} ms")
            count, stat_n, stat_ms = count + 1, stat_n + 1, stat_ms + ms

            now = time.monotonic()
            if now - stat_wall >= args.stats_every:
                print_stats(now - stat_wall, time.process_time() - stat_cpu, stat_n, stat_ms)
                stat_wall, stat_cpu, stat_n, stat_ms = now, time.process_time(), 0, 0.0
            if period:
                time.sleep(max(0.0, period - (time.monotonic() - started)))
            wall = time.monotonic() - started
            status = f"{1 / wall:.1f} det/s  {ms:.0f} ms  CPU {100 * (time.process_time() - cpu0) / wall / cores:.0f}%"
    finally:
        if output:
            output.close()
        if stat_n:
            print_stats(time.monotonic() - stat_wall, time.process_time() - stat_cpu, stat_n, stat_ms)


def print_stats(wall, cpu, n, ms):
    line = (f"[stats] {n / wall:.2f} det/s | {ms / n:.0f} ms/inference | "
            f"CPU {100 * cpu / wall / os.cpu_count():.0f}% of all {os.cpu_count()} cores")
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        line += f" | peak RAM {rss / (1024 ** 2 if sys.platform == 'darwin' else 1024):.0f} MB"
    except ImportError:
        pass
    try:
        temp = int(Path("/sys/class/thermal/thermal_zone0/temp").read_text()) / 1000
        line += f" | SoC {temp:.0f} C"
    except (OSError, ValueError):
        pass
    print(line, file=sys.stderr, flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
