"""Automated tests for image loading, validation, and preprocessing."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from src.config import CLASS_TO_INDEX, IMG_SIZE, INDEX_TO_CLASS
from src.data_loader import resolve_split_dirs
from src.preprocessing import (
    load_rgb_image,
    preprocess_array_for_model,
    preprocess_image,
    validate_image_file,
)


def test_class_label_mapping_consistency():
    assert CLASS_TO_INDEX == {"bird": 0, "drone": 1}
    assert INDEX_TO_CLASS == {0: "bird", 1: "drone"}


def test_load_rgb_image_from_pil_and_resize():
    img = Image.new("RGBA", (400, 300), color=(120, 200, 80, 255))
    rgb = load_rgb_image(img, target_size=IMG_SIZE)
    assert rgb.mode == "RGB"
    assert rgb.size == (224, 224)


def test_preprocess_image_custom_cnn_range():
    arr = np.full((100, 150, 3), 255, dtype=np.uint8)
    tensor = preprocess_image(arr, model_type="custom_cnn", add_batch_dim=True)
    assert tensor.shape == (1, 224, 224, 3)
    assert tensor.dtype == np.float32
    assert np.isclose(tensor.max(), 1.0)
    assert np.isclose(tensor.min(), 1.0)


def test_preprocess_array_mobilenetv2_range():
    arr = np.zeros((224, 224, 3), dtype=np.float32)
    out_zero = preprocess_array_for_model(arr, model_type="mobilenetv2")
    assert np.isclose(out_zero.min(), -1.0)

    arr_255 = np.full((224, 224, 3), 255.0, dtype=np.float32)
    out_max = preprocess_array_for_model(arr_255, model_type="mobilenetv2")
    assert np.isclose(out_max.max(), 1.0)


def test_validate_image_file_handles_corrupted_and_missing(tmp_path):
    missing = tmp_path / "missing.jpg"
    ok, _ = validate_image_file(missing)
    assert not ok

    corrupted = tmp_path / "bad.jpg"
    corrupted.write_bytes(b"not-a-valid-jpeg")
    ok, _ = validate_image_file(corrupted)
    assert not ok

    valid = tmp_path / "good.jpg"
    Image.new("RGB", (64, 64), color=(10, 20, 30)).save(valid)
    ok, msg = validate_image_file(valid)
    assert ok
    assert msg == "OK"


def test_resolve_split_dirs_supports_valid_and_validation(tmp_path):
    (tmp_path / "train").mkdir()
    (tmp_path / "validation").mkdir()
    (tmp_path / "test").mkdir()
    splits = resolve_split_dirs(tmp_path)
    assert set(splits.keys()) == {"train", "validation", "test"}
