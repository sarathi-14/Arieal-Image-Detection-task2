"""Training-only data augmentation pipeline for aerial Bird vs. Drone images."""

from __future__ import annotations

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src.config import DEFAULT_SEED, IMG_HEIGHT, IMG_WIDTH


def build_augmentation_layer(seed: int = DEFAULT_SEED) -> keras.Sequential:
    """Create a Keras Sequential augmentation pipeline for training images only.

    Uses realistic aerial transformations:
    - Horizontal flip (never vertical flip, which would invert sky/ground context)
    - Small rotation (+/- 15 degrees)
    - Zoom (+/- 15%)
    - Random crop & resize back to 224x224
    - Brightness adjustment (+/- 15%)
    """
    return keras.Sequential(
        [
            layers.RandomFlip("horizontal", seed=seed),
            layers.RandomRotation(0.08, fill_mode="reflect", seed=seed),
            layers.RandomZoom(height_factor=(-0.15, 0.15), width_factor=(-0.15, 0.15), seed=seed),
            layers.RandomBrightness(factor=0.15, value_range=(0.0, 255.0), seed=seed),
            layers.RandomContrast(factor=0.1, seed=seed),
            layers.Resizing(IMG_HEIGHT, IMG_WIDTH),
        ],
        name="aerial_training_augmentation",
    )


def augment_batch(images: tf.Tensor, augmentation_layer: keras.Sequential, training: bool = True) -> tf.Tensor:
    """Apply augmentation only when training=True."""
    if not training:
        return images
    return augmentation_layer(images, training=True)
