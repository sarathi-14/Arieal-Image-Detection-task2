"""Reusable classification inference module decoupled from UI code."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Dict, List, Optional

from tensorflow import keras

from src.config import (
    CLASSIFICATION_MODELS_DIR,
    DISPLAY_LABELS,
    INDEX_TO_CLASS,
    MODEL_DISPLAY_NAMES,
    MODEL_FILES,
)
from src.preprocessing import ImageInput, preprocess_image


def get_available_classification_models() -> Dict[str, Path]:
    """Return a mapping of model_key -> saved .keras path for models present on disk."""
    available: Dict[str, Path] = {}
    for key, filename in MODEL_FILES.items():
        path = CLASSIFICATION_MODELS_DIR / filename
        if path.exists() and path.is_file():
            available[key] = path
    return available


def load_classification_model(model_key: str) -> keras.Model:
    """Load a trained Keras classification model by its key."""
    if model_key not in MODEL_FILES:
        raise ValueError(f"Unknown model key '{model_key}'. Expected one of {list(MODEL_FILES.keys())}.")
    model_path = CLASSIFICATION_MODELS_DIR / MODEL_FILES[model_key]
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{model_path}'. "
            "Train the model first before running inference."
        )
    return keras.models.load_model(model_path)


def compute_binary_prediction(prob_drone: float) -> Dict[str, object]:
    """Convert sigmoid probability P(drone) into class label, display label, and confidence.

    Consistent with CLASS_TO_INDEX = {'bird': 0, 'drone': 1}.
    """
    prob_drone = float(min(max(prob_drone, 0.0), 1.0))
    prob_bird = 1.0 - prob_drone

    if prob_drone >= 0.5:
        predicted_index = 1
        confidence = prob_drone
    else:
        predicted_index = 0
        confidence = prob_bird

    predicted_class = INDEX_TO_CLASS[predicted_index]
    return {
        "predicted_class": predicted_class,
        "display_label": DISPLAY_LABELS[predicted_class],
        "confidence_pct": round(confidence * 100.0, 2),
        "probabilities": {
            "bird": round(prob_bird * 100.0, 2),
            "drone": round(prob_drone * 100.0, 2),
        },
    }


def predict_image(
    image_input: ImageInput,
    model_key: str,
    model: Optional[keras.Model] = None,
) -> Dict[str, object]:
    """Run end-to-end preprocessing and classification on a single image."""
    loaded_model = model if model is not None else load_classification_model(model_key)

    start = time.perf_counter()
    batch_tensor = preprocess_image(image_input, model_type=model_key, add_batch_dim=True)
    raw_pred = loaded_model.predict(batch_tensor, verbose=0)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)

    prob_drone = float(raw_pred[0][0])
    result = compute_binary_prediction(prob_drone)
    result["inference_time_ms"] = elapsed_ms
    result["model_key"] = model_key
    result["model_name"] = MODEL_DISPLAY_NAMES.get(model_key, model_key)
    return result
