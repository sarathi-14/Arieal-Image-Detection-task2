"""Automated tests for model building, prediction logic, and missing-model handling."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from detection.detect import is_yolo_available, load_yolo_model
from src.model_builder import build_custom_cnn
from src.predict import compute_binary_prediction, load_classification_model, predict_image


def test_compute_binary_prediction_bird():
    res = compute_binary_prediction(0.15)
    assert res["predicted_class"] == "bird"
    assert res["display_label"] == "BIRD DETECTED"
    assert res["confidence_pct"] == 85.0
    assert res["probabilities"] == {"bird": 85.0, "drone": 15.0}


def test_compute_binary_prediction_drone():
    res = compute_binary_prediction(0.88)
    assert res["predicted_class"] == "drone"
    assert res["display_label"] == "DRONE DETECTED"
    assert res["confidence_pct"] == 88.0
    assert res["probabilities"] == {"bird": 12.0, "drone": 88.0}


def test_custom_cnn_build_and_predict():
    model = build_custom_cnn()
    sample = Image.new("RGB", (256, 256), color=(100, 150, 200))
    res = predict_image(sample, model_key="custom_cnn", model=model)
    assert res["predicted_class"] in ("bird", "drone")
    assert 0.0 <= res["confidence_pct"] <= 100.0
    assert np.isclose(res["probabilities"]["bird"] + res["probabilities"]["drone"], 100.0, atol=0.05)
    assert res["inference_time_ms"] >= 0.0


def test_missing_model_raises_file_not_found(tmp_path, monkeypatch):
    monkeypatch.setattr("src.predict.CLASSIFICATION_MODELS_DIR", tmp_path)
    with pytest.raises(FileNotFoundError):
        load_classification_model("custom_cnn")


def test_yolo_missing_weights_handled(tmp_path):
    missing_weights = tmp_path / "nonexistent.pt"
    assert not is_yolo_available(missing_weights)
    with pytest.raises(FileNotFoundError):
        load_yolo_model(missing_weights)
