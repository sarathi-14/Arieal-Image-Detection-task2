"""Dataset validation and YOLOv8n training script for Bird & Drone detection."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml

from src.config import (
    DETECTION_DIR,
    DETECTION_MODELS_DIR,
    EVALUATION_REPORTS_DIR,
    VALID_IMAGE_EXTENSIONS,
    YOLO_DEFAULT_WEIGHTS,
    ensure_project_dirs,
    get_detection_dataset_dir,
)


def inspect_yolo_dataset(dataset_dir: Optional[Path] = None) -> Dict[str, object]:
    """Validate splits, image-label pairs, and YOLO bounding box coordinates."""
    root = dataset_dir or get_detection_dataset_dir()
    if root is None or not root.exists():
        raise FileNotFoundError(
            "Object detection dataset not found. "
            "Place 'object_detection_Dataset' inside 'data/' or the project root."
        )

    summary: Dict[str, object] = {
        "dataset_dir": str(root),
        "splits": {},
        "class_ids_found": set(),
        "missing_labels": [],
        "invalid_annotations": [],
    }

    for split_alias, candidates in (
        ("train", ["train"]),
        ("valid", ["valid", "validation", "val"]),
        ("test", ["test"]),
    ):
        split_dir = next((root / c for c in candidates if (root / c).is_dir()), None)
        if split_dir is None:
            continue

        images_dir = split_dir / "images" if (split_dir / "images").is_dir() else split_dir
        labels_dir = split_dir / "labels" if (split_dir / "labels").is_dir() else split_dir

        images = [p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in VALID_IMAGE_EXTENSIONS]
        missing = 0
        invalid = 0

        for img_path in images:
            lbl_path = labels_dir / f"{img_path.stem}.txt"
            if not lbl_path.exists():
                missing += 1
                summary["missing_labels"].append(str(img_path))
                continue

            with open(lbl_path, "r", encoding="utf-8") as fh:
                for line_num, line in enumerate(fh, start=1):
                    parts = line.strip().split()
                    if not parts:
                        continue
                    if len(parts) != 5:
                        invalid += 1
                        summary["invalid_annotations"].append((str(lbl_path), line_num, "Expected 5 values"))
                        continue
                    try:
                        cls_id = int(parts[0])
                        coords = [float(v) for v in parts[1:]]
                    except ValueError:
                        invalid += 1
                        summary["invalid_annotations"].append((str(lbl_path), line_num, "Non-numeric value"))
                        continue

                    summary["class_ids_found"].add(cls_id)
                    xc, yc, w, h = coords
                    if not (0.0 <= xc <= 1.0 and 0.0 <= yc <= 1.0 and 0.0 < w <= 1.0 and 0.0 < h <= 1.0):
                        invalid += 1
                        summary["invalid_annotations"].append((str(lbl_path), line_num, f"Out-of-range bbox: {coords}"))

        summary["splits"][split_alias] = {
            "images": len(images),
            "missing_labels": missing,
            "invalid_annotations": invalid,
            "images_dir": str(images_dir),
            "labels_dir": str(labels_dir),
        }

    summary["class_ids_found"] = sorted(summary["class_ids_found"])
    return summary


def resolve_or_create_data_yaml(dataset_dir: Path, class_names: Optional[List[str]] = None) -> Path:
    """Use existing data.yaml in dataset_dir if present, otherwise generate detection/data.yaml."""
    existing_yaml = dataset_dir / "data.yaml"
    if existing_yaml.exists():
        return existing_yaml

    names = class_names or ["bird", "drone"]
    splits = inspect_yolo_dataset(dataset_dir)["splits"]
    yaml_payload = {
        "path": str(dataset_dir.resolve()),
        "train": splits["train"]["images_dir"] if "train" in splits else "train/images",
        "val": splits["valid"]["images_dir"] if "valid" in splits else "valid/images",
        "test": splits["test"]["images_dir"] if "test" in splits else "test/images",
        "nc": len(names),
        "names": {idx: name for idx, name in enumerate(names)},
    }
    target_yaml = DETECTION_DIR / "data.yaml"
    with open(target_yaml, "w", encoding="utf-8") as fh:
        yaml.safe_dump(yaml_payload, fh, sort_keys=False)
    return target_yaml


def train_yolov8(
    dataset_dir: Optional[Path] = None,
    epochs: int = 15,
    imgsz: int = 640,
    batch: int = 8,
    base_weights: str = "yolov8n.pt",
) -> Dict[str, object]:
    """Train lightweight YOLOv8n on the verified detection dataset."""
    ensure_project_dirs()
    root = dataset_dir or get_detection_dataset_dir()
    if root is None:
        raise FileNotFoundError("Object detection dataset directory not found.")

    inspection = inspect_yolo_dataset(root)
    print("Dataset inspection:", json.dumps(inspection["splits"], indent=2))
    print("Class IDs found:", inspection["class_ids_found"])

    data_yaml = resolve_or_create_data_yaml(root)

    import torch
    from ultralytics import YOLO

    device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(base_weights)
    results = model.train(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        device=device,
        project=str(DETECTION_MODELS_DIR / "runs"),
        name="yolov8n_aerial",
        exist_ok=True,
    )

    best_src = Path(results.save_dir) / "weights" / "best.pt"
    if best_src.exists():
        shutil.copy2(best_src, YOLO_DEFAULT_WEIGHTS)

    metrics = model.val(data=str(data_yaml), split="test" if "test" in inspection["splits"] else "val")
    eval_summary = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "mAP50": float(metrics.box.map50),
        "mAP50_95": float(metrics.box.map),
        "weights_path": str(YOLO_DEFAULT_WEIGHTS),
    }
    with open(EVALUATION_REPORTS_DIR / "yolo_evaluation.json", "w", encoding="utf-8") as fh:
        json.dump(eval_summary, fh, indent=2)

    return eval_summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate detection dataset and train YOLOv8n.")
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    args = parser.parse_args()

    train_yolov8(
        dataset_dir=args.dataset_dir,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )
