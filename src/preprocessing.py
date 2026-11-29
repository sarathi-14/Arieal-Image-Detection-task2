"""Image loading and model-specific preprocessing utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple, Union

import numpy as np
from PIL import Image, UnidentifiedImageError

from src.config import IMG_SIZE, VALID_IMAGE_EXTENSIONS

ImageInput = Union[str, Path, Image.Image, np.ndarray]


def validate_image_file(image_path: Union[str, Path]) -> Tuple[bool, str]:
    """Verify that an image file exists, has a supported extension, and is readable.

    Does not modify or delete the original file.
    """
    path = Path(image_path)
    if not path.exists() or not path.is_file():
        return False, f"File does not exist: {path}"
    if path.suffix.lower() not in VALID_IMAGE_EXTENSIONS:
        return False, f"Unsupported image extension: {path.suffix}"
    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.convert("RGB")
        return True, "OK"
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        return False, f"Corrupted or unreadable image: {exc}"


def load_rgb_image(image_input: ImageInput, target_size: Tuple[int, int] = IMG_SIZE) -> Image.Image:
    """Load an image from a path, PIL Image, or NumPy array and resize to RGB."""
    if isinstance(image_input, (str, Path)):
        path = Path(image_input)
        if not path.exists():
            raise FileNotFoundError(f"Image file not found: {path}")
        try:
            with Image.open(path) as img:
                rgb_img = img.convert("RGB")
                return rgb_img.resize((target_size[1], target_size[0]), Image.Resampling.BILINEAR)
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"Failed to load image '{path}': {exc}") from exc

    if isinstance(image_input, Image.Image):
        rgb_img = image_input.convert("RGB")
        return rgb_img.resize((target_size[1], target_size[0]), Image.Resampling.BILINEAR)

    if isinstance(image_input, np.ndarray):
        arr = image_input
        if arr.ndim == 2:
            arr = np.stack([arr] * 3, axis=-1)
        elif arr.ndim == 3 and arr.shape[-1] == 4:
            arr = arr[:, :, :3]
        elif arr.ndim != 3 or arr.shape[-1] != 3:
            raise ValueError(f"Expected 2D or 3D RGB/RGBA array, got shape {arr.shape}")

        if arr.dtype != np.uint8:
            if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.0:
                arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        rgb_img = Image.fromarray(arr, mode="RGB")
        return rgb_img.resize((target_size[1], target_size[0]), Image.Resampling.BILINEAR)

    raise TypeError(f"Unsupported image input type: {type(image_input)}")


def preprocess_array_for_model(img_array: np.ndarray, model_type: str = "custom_cnn") -> np.ndarray:
    """Apply architecture-specific preprocessing to a float32 RGB image array [0..255].

    Supported model_type values:
    - 'custom_cnn': scales pixel values to [0.0, 1.0]
    - 'mobilenetv2': scales pixel values to [-1.0, 1.0]
    - 'efficientnetb0': expects [0.0, 255.0] float32 (EfficientNetB0 has internal Rescaling)
    - 'resnet50': Caffe-style BGR conversion & ImageNet mean subtraction
    """
    arr = np.asarray(img_array, dtype=np.float32)
    key = model_type.lower().strip()

    if key == "custom_cnn":
        return arr / 255.0

    if key == "mobilenetv2":
        from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

        return preprocess_input(arr.copy())

    if key == "efficientnetb0":
        from tensorflow.keras.applications.efficientnet import preprocess_input

        return preprocess_input(arr.copy())

    if key == "resnet50":
        from tensorflow.keras.applications.resnet50 import preprocess_input

        return preprocess_input(arr.copy())

    raise ValueError(
        f"Unknown model_type '{model_type}'. Expected one of: "
        "'custom_cnn', 'mobilenetv2', 'efficientnetb0', 'resnet50'."
    )


def preprocess_tensor_for_model(img_tensor, model_type: str = "custom_cnn"):
    """Apply architecture-specific preprocessing to a symbolic or eager tf.Tensor [0..255]."""
    import tensorflow as tf

    x = tf.cast(img_tensor, tf.float32)
    key = model_type.lower().strip()

    if key == "custom_cnn":
        return x / 255.0

    if key == "mobilenetv2":
        return tf.keras.applications.mobilenet_v2.preprocess_input(x)

    if key == "efficientnetb0":
        return tf.keras.applications.efficientnet.preprocess_input(x)

    if key == "resnet50":
        return tf.keras.applications.resnet50.preprocess_input(x)

    raise ValueError(
        f"Unknown model_type '{model_type}'. Expected one of: "
        "'custom_cnn', 'mobilenetv2', 'efficientnetb0', 'resnet50'."
    )


def preprocess_image(
    image_input: ImageInput,
    model_type: str = "custom_cnn",
    target_size: Tuple[int, int] = IMG_SIZE,
    add_batch_dim: bool = True,
) -> np.ndarray:
    """Load, resize to 224x224 RGB, and apply model-specific preprocessing."""
    pil_img = load_rgb_image(image_input, target_size=target_size)
    arr = np.asarray(pil_img, dtype=np.float32)
    processed = preprocess_array_for_model(arr, model_type=model_type)
    if add_batch_dim:
        processed = np.expand_dims(processed, axis=0)
    return processed
