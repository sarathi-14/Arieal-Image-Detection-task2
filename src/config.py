"""Central configuration for Aerial Object Classification & Detection."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Project root directory
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Dataset directories (supports either data/<name> or <name> at project root)
DATA_DIR: Path = PROJECT_ROOT / "data"
CLASSIFICATION_DATASET_CANDIDATES: List[Path] = [
    DATA_DIR / "classification_dataset",
    PROJECT_ROOT / "classification_dataset",
]
DETECTION_DATASET_CANDIDATES: List[Path] = [
    DATA_DIR / "object_detection_Dataset",
    PROJECT_ROOT / "object_detection_Dataset",
]

# Model & output directories
MODELS_DIR: Path = PROJECT_ROOT / "models"
CLASSIFICATION_MODELS_DIR: Path = MODELS_DIR / "classification"
DETECTION_MODELS_DIR: Path = MODELS_DIR / "detection"

OUTPUTS_DIR: Path = PROJECT_ROOT / "outputs"
CHARTS_DIR: Path = OUTPUTS_DIR / "charts"
CONFUSION_MATRICES_DIR: Path = OUTPUTS_DIR / "confusion_matrices"
EVALUATION_REPORTS_DIR: Path = OUTPUTS_DIR / "evaluation_reports"
PREDICTIONS_DIR: Path = OUTPUTS_DIR / "predictions"

DETECTION_DIR: Path = PROJECT_ROOT / "detection"

# Image & training defaults (CPU-friendly)
IMG_HEIGHT: int = 224
IMG_WIDTH: int = 224
IMG_SIZE: Tuple[int, int] = (IMG_HEIGHT, IMG_WIDTH)
IMG_CHANNELS: int = 3
INPUT_SHAPE: Tuple[int, int, int] = (IMG_HEIGHT, IMG_WIDTH, IMG_CHANNELS)

# Consistent binary class mapping: 0 -> Bird, 1 -> Drone
CLASS_NAMES: List[str] = ["bird", "drone"]
CLASS_TO_INDEX: Dict[str, int] = {"bird": 0, "drone": 1}
INDEX_TO_CLASS: Dict[int, str] = {0: "bird", 1: "drone"}
DISPLAY_LABELS: Dict[str, str] = {
    "bird": "BIRD DETECTED",
    "drone": "DRONE DETECTED",
}

VALID_IMAGE_EXTENSIONS: Tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Training hyperparameters
DEFAULT_BATCH_SIZE: int = 16
DEFAULT_SEED: int = 42
CNN_EPOCHS: int = 20
TRANSFER_HEAD_EPOCHS: int = 10
TRANSFER_FINETUNE_EPOCHS: int = 8
CNN_LEARNING_RATE: float = 1e-3
TRANSFER_HEAD_LR: float = 1e-3
TRANSFER_FINETUNE_LR: float = 1e-5

# Supported model keys and saved filenames
MODEL_FILES: Dict[str, str] = {
    "custom_cnn": "custom_cnn_best.keras",
    "mobilenetv2": "mobilenetv2_best.keras",
    "efficientnetb0": "efficientnetb0_best.keras",
    "resnet50": "resnet50_best.keras",
}

MODEL_DISPLAY_NAMES: Dict[str, str] = {
    "custom_cnn": "Custom CNN",
    "mobilenetv2": "MobileNetV2",
    "efficientnetb0": "EfficientNetB0",
    "resnet50": "ResNet50",
}

YOLO_DEFAULT_WEIGHTS: Path = DETECTION_MODELS_DIR / "yolov8n_best.pt"


def resolve_dataset_dir(candidates: List[Path]) -> Optional[Path]:
    """Return the first existing directory from a list of candidate paths."""
    for path in candidates:
        if path.exists() and path.is_dir():
            return path
    return None


def get_classification_dataset_dir() -> Optional[Path]:
    """Locate the classification dataset directory if present."""
    return resolve_dataset_dir(CLASSIFICATION_DATASET_CANDIDATES)


def get_detection_dataset_dir() -> Optional[Path]:
    """Locate the object detection dataset directory if present."""
    return resolve_dataset_dir(DETECTION_DATASET_CANDIDATES)


def ensure_project_dirs() -> None:
    """Create required output and model directories if they do not exist."""
    for directory in (
        CLASSIFICATION_MODELS_DIR,
        DETECTION_MODELS_DIR,
        CHARTS_DIR,
        CONFUSION_MATRICES_DIR,
        EVALUATION_REPORTS_DIR,
        PREDICTIONS_DIR,
    ):
        directory.mkdir(parents=True, exist_ok=True)


def configure_runtime() -> Dict[str, object]:
    """Configure environment variables and detect CPU/GPU compute availability."""
    if "KERAS_HOME" not in os.environ:
        keras_cache = PROJECT_ROOT / ".keras"
        keras_cache.mkdir(parents=True, exist_ok=True)
        os.environ["KERAS_HOME"] = str(keras_cache)

    import tensorflow as tf

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            try:
                tf.config.experimental.set_memory_growth(gpu, True)
            except RuntimeError:
                pass
        device_info = f"GPU ({len(gpus)} detected)"
    else:
        device_info = "CPU"

    return {
        "tensorflow_version": tf.__version__,
        "gpus": [g.name for g in gpus],
        "device": device_info,
        "cpu_threads": os.cpu_count() or 1,
    }
