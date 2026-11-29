"""Optional YOLOv8 object detection package."""

import os
from pathlib import Path

if "YOLO_CONFIG_DIR" not in os.environ:
    _yolo_cfg = Path(__file__).resolve().parent.parent / ".ultralytics"
    _yolo_cfg.mkdir(parents=True, exist_ok=True)
    os.environ["YOLO_CONFIG_DIR"] = str(_yolo_cfg)
