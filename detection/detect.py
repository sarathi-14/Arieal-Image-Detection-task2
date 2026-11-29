"""Reusable YOLOv8 object detection inference module."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
from PIL import Image

from src.config import YOLO_DEFAULT_WEIGHTS


def is_yolo_available(weights_path: Path = YOLO_DEFAULT_WEIGHTS) -> bool:
    """Return True if trained YOLOv8 detection weights exist on disk."""
    return weights_path.exists() and weights_path.is_file()


def load_yolo_model(weights_path: Path = YOLO_DEFAULT_WEIGHTS):
    """Load trained Ultralytics YOLOv8 model from disk."""
    if not is_yolo_available(weights_path):
        raise FileNotFoundError(
            f"Trained YOLOv8 weights not found at '{weights_path}'. "
            "Train the optional detection model before running object detection."
        )
    from ultralytics import YOLO

    return YOLO(str(weights_path))


def detect_objects(
    image_input: Union[str, Path, Image.Image, np.ndarray],
    conf_threshold: float = 0.25,
    weights_path: Path = YOLO_DEFAULT_WEIGHTS,
    model=None,
) -> Dict[str, object]:
    """Run YOLOv8 inference on a single image and return annotated RGB image + detections."""
    yolo_model = model if model is not None else load_yolo_model(weights_path)

    if isinstance(image_input, (str, Path)):
        pil_img = Image.open(image_input).convert("RGB")
        source = np.asarray(pil_img)
    elif isinstance(image_input, Image.Image):
        source = np.asarray(image_input.convert("RGB"))
    elif isinstance(image_input, np.ndarray):
        source = image_input
    else:
        raise TypeError(f"Unsupported image input type: {type(image_input)}")

    start = time.perf_counter()
    results = yolo_model.predict(source=source, conf=conf_threshold, verbose=False)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    result = results[0]
    annotated_bgr = result.plot()
    annotated_rgb = annotated_bgr[:, :, ::-1].copy()

    detections: List[Dict[str, object]] = []
    names = result.names or {}
    if result.boxes is not None:
        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            conf = float(box.conf[0].item())
            xyxy = [round(float(v), 2) for v in box.xyxy[0].tolist()]
            detections.append(
                {
                    "class_id": cls_id,
                    "class_name": str(names.get(cls_id, cls_id)).upper(),
                    "confidence_pct": round(conf * 100.0, 2),
                    "bbox_xyxy": xyxy,
                }
            )

    return {
        "annotated_image": Image.fromarray(annotated_rgb),
        "detections": detections,
        "count": len(detections),
        "inference_time_ms": elapsed_ms,
    }
