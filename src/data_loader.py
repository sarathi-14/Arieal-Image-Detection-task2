"""Dataset inspection and tf.data pipeline loader for classification."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import tensorflow as tf

from src.augmentation import build_augmentation_layer
from src.config import (
    CLASS_NAMES,
    CLASS_TO_INDEX,
    DEFAULT_BATCH_SIZE,
    DEFAULT_SEED,
    IMG_SIZE,
    VALID_IMAGE_EXTENSIONS,
    get_classification_dataset_dir,
)
from src.preprocessing import preprocess_tensor_for_model, validate_image_file


def resolve_split_dirs(dataset_dir: Path) -> Dict[str, Path]:
    """Resolve train, validation ('valid' or 'validation'), and test directories."""
    splits: Dict[str, Path] = {}
    train_dir = dataset_dir / "train"
    if train_dir.is_dir():
        splits["train"] = train_dir

    for val_name in ("valid", "validation", "val"):
        val_dir = dataset_dir / val_name
        if val_dir.is_dir():
            splits["validation"] = val_dir
            break

    test_dir = dataset_dir / "test"
    if test_dir.is_dir():
        splits["test"] = test_dir

    return splits


def scan_classification_dataset(
    dataset_dir: Optional[Path] = None,
    verify_images: bool = False,
) -> Dict[str, object]:
    """Inspect split folders, class counts, extensions, and optional readability."""
    root = dataset_dir or get_classification_dataset_dir()
    if root is None or not root.exists():
        raise FileNotFoundError(
            "Classification dataset directory not found. "
            "Place 'classification_dataset' inside 'data/' or the project root."
        )

    split_dirs = resolve_split_dirs(root)
    counts: Dict[str, Dict[str, int]] = {}
    corrupted: List[Tuple[str, str]] = []
    extensions: Dict[str, int] = {}

    for split_name, split_path in split_dirs.items():
        counts[split_name] = {}
        for class_dir in sorted(p for p in split_path.iterdir() if p.is_dir()):
            cls_name = class_dir.name.lower()
            files = [
                f for f in class_dir.iterdir()
                if f.is_file() and f.suffix.lower() in VALID_IMAGE_EXTENSIONS
            ]
            counts[split_name][cls_name] = len(files)
            for f in files:
                ext = f.suffix.lower()
                extensions[ext] = extensions.get(ext, 0) + 1
                if verify_images:
                    ok, msg = validate_image_file(f)
                    if not ok:
                        corrupted.append((str(f), msg))

    return {
        "dataset_dir": str(root),
        "splits": {k: str(v) for k, v in split_dirs.items()},
        "counts": counts,
        "extensions": extensions,
        "corrupted": corrupted,
    }


def collect_split_files(split_dir: Path) -> Tuple[List[str], List[int]]:
    """Collect image paths and consistent binary labels (0=bird, 1=drone) for a split."""
    file_paths: List[str] = []
    labels: List[int] = []

    for class_name in CLASS_NAMES:
        # Match directory case-insensitively
        matched_dirs = [
            d for d in split_dir.iterdir()
            if d.is_dir() and d.name.lower() == class_name
        ]
        if not matched_dirs:
            raise FileNotFoundError(f"Expected class folder '{class_name}' in {split_dir}")
        class_dir = matched_dirs[0]
        label = CLASS_TO_INDEX[class_name]

        for img_path in sorted(class_dir.iterdir()):
            if img_path.is_file() and img_path.suffix.lower() in VALID_IMAGE_EXTENSIONS:
                file_paths.append(str(img_path))
                labels.append(label)

    return file_paths, labels


def _decode_and_resize(file_path: tf.Tensor, label: tf.Tensor) -> Tuple[tf.Tensor, tf.Tensor]:
    """Read an image file, decode RGB, and resize to 224x224 in [0..255] float32."""
    raw = tf.io.read_file(file_path)
    img = tf.image.decode_image(raw, channels=3, expand_animations=False)
    img.set_shape([None, None, 3])
    img = tf.image.resize(img, IMG_SIZE, method=tf.image.ResizeMethod.BILINEAR)
    img = tf.cast(img, tf.float32)
    return img, tf.cast(label, tf.float32)


def build_classification_datasets(
    dataset_dir: Optional[Path] = None,
    model_type: str = "custom_cnn",
    batch_size: int = DEFAULT_BATCH_SIZE,
    augment_train: bool = True,
    seed: int = DEFAULT_SEED,
) -> Dict[str, tf.data.Dataset]:
    """Create train, validation, and test tf.data.Dataset pipelines.

    - Prevents data leakage by loading strictly from separate split directories.
    - Applies augmentation to the training split only.
    - Applies model-specific preprocessing consistently across all splits.
    """
    root = dataset_dir or get_classification_dataset_dir()
    if root is None or not root.exists():
        raise FileNotFoundError(
            "Classification dataset directory not found. "
            "Place 'classification_dataset' inside 'data/' or the project root."
        )

    split_dirs = resolve_split_dirs(root)
    if "train" not in split_dirs or "validation" not in split_dirs or "test" not in split_dirs:
        raise FileNotFoundError(
            f"Expected train, valid/validation, and test directories in {root}. Found: {list(split_dirs.keys())}"
        )

    aug_layer = build_augmentation_layer(seed=seed) if augment_train else None
    datasets: Dict[str, tf.data.Dataset] = {}

    for split_name in ("train", "validation", "test"):
        paths, labels = collect_split_files(split_dirs[split_name])
        ds = tf.data.Dataset.from_tensor_slices((paths, labels))
        if split_name == "train":
            ds = ds.shuffle(buffer_size=len(paths), seed=seed, reshuffle_each_iteration=True)

        ds = ds.map(_decode_and_resize, num_parallel_calls=tf.data.AUTOTUNE)
        ds = ds.batch(batch_size)

        if split_name == "train" and aug_layer is not None:
            ds = ds.map(
                lambda x, y: (aug_layer(x, training=True), y),
                num_parallel_calls=tf.data.AUTOTUNE,
            )

        ds = ds.map(
            lambda x, y: (preprocess_tensor_for_model(x, model_type=model_type), y),
            num_parallel_calls=tf.data.AUTOTUNE,
        )
        ds = ds.prefetch(tf.data.AUTOTUNE)
        datasets[split_name] = ds

    return datasets
