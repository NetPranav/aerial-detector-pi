PyTorch checkpoints (Ultralytics format, load with `YOLO("file.pt")`; classes 0 person, 1 truck, 2 building).

| File | What |
|---|---|
| `ours_n_best.pt` | YOLO11n student, the `ours_n_*` models were exported from it |
| `ours_s_best.pt` | YOLO11s student, the `ours_s_*` models were exported from it |
| `teacher_person_truck_best.pt`, `teacher_building_best.pt` | YOLO11s teachers that pseudo-labelled the missing classes in training |
| `onnx/*.onnx` | 416x320 ONNX exports of both students |

NCNN versions for the Pi (320x256, 416x320, 640x480) are in `../models/`.
