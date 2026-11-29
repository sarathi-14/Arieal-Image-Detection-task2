"""Streamlit caching, image decoding, and visualization helpers."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from detection.detect import detect_objects, is_yolo_available, load_yolo_model
from src.config import (
    CHARTS_DIR,
    CONFUSION_MATRICES_DIR,
    EVALUATION_REPORTS_DIR,
    MODEL_DISPLAY_NAMES,
)
from src.predict import (
    get_available_classification_models,
    load_classification_model,
    predict_image,
)


@st.cache_resource(show_spinner="Loading classification model...")
def get_cached_classifier(model_key: str):
    """Load and cache a Keras classification model across predictions."""
    return load_classification_model(model_key)


@st.cache_resource(show_spinner="Loading YOLOv8 detection model...")
def get_cached_yolo():
    """Load and cache the YOLOv8 detection model across predictions."""
    return load_yolo_model()


def decode_uploaded_image(uploaded_file) -> Tuple[Optional[Image.Image], Optional[str]]:
    """Safely decode an uploaded Streamlit file into an RGB PIL Image."""
    if uploaded_file is None:
        return None, "No file uploaded."
    try:
        image_bytes = uploaded_file.getvalue()
        with Image.open(io.BytesIO(image_bytes)) as img:
            img.verify()
        with Image.open(io.BytesIO(image_bytes)) as img:
            return img.convert("RGB"), None
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return None, f"Unable to read image file: {exc}"


def run_cached_classification(image: Image.Image, model_key: str) -> Dict[str, object]:
    """Run classification using a cached Keras model."""
    model = get_cached_classifier(model_key)
    return predict_image(image, model_key=model_key, model=model)


def run_cached_detection(image: Image.Image, conf_threshold: float) -> Dict[str, object]:
    """Run YOLOv8 detection using a cached Ultralytics model."""
    model = get_cached_yolo()
    return detect_objects(image, conf_threshold=conf_threshold, model=model)


def pil_to_png_bytes(image: Image.Image) -> bytes:
    """Convert a PIL Image to PNG bytes for Streamlit download."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    return buf.getvalue()


def load_evaluation_artifacts() -> Dict[str, object]:
    """Load actual saved evaluation CSV, charts, and confusion matrices."""
    csv_path = EVALUATION_REPORTS_DIR / "model_comparison.csv"
    comparison_df = pd.read_csv(csv_path) if csv_path.exists() else None

    comparison_chart = CHARTS_DIR / "model_comparison.png"
    history_charts = sorted(CHARTS_DIR.glob("*_training_history.png"))
    confusion_matrices = sorted(CONFUSION_MATRICES_DIR.glob("*_confusion_matrix.png"))

    return {
        "comparison_df": comparison_df,
        "comparison_chart": comparison_chart if comparison_chart.exists() else None,
        "history_charts": history_charts,
        "confusion_matrices": confusion_matrices,
    }


def list_classifier_options() -> Dict[str, str]:
    """Return {model_key: display_name} for trained classification models on disk."""
    available = get_available_classification_models()
    return {key: MODEL_DISPLAY_NAMES.get(key, key) for key in available}


def yolo_ready() -> bool:
    """Check whether trained YOLOv8 weights are available."""
    return is_yolo_available()
