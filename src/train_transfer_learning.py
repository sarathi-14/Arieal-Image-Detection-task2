"""Transfer learning training script (MobileNetV2, EfficientNetB0, ResNet50)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

from tensorflow import keras

from src.config import (
    CLASSIFICATION_MODELS_DIR,
    DEFAULT_BATCH_SIZE,
    EVALUATION_REPORTS_DIR,
    MODEL_FILES,
    TRANSFER_FINETUNE_EPOCHS,
    TRANSFER_HEAD_EPOCHS,
    configure_runtime,
    ensure_project_dirs,
)
from src.data_loader import build_classification_datasets
from src.model_builder import build_transfer_model, unfreeze_for_fine_tuning


def _merge_histories(h1: Dict[str, List[float]], h2: Dict[str, List[float]]) -> Dict[str, List[float]]:
    merged: Dict[str, List[float]] = {}
    for key in set(h1.keys()) | set(h2.keys()):
        merged[key] = [float(v) for v in h1.get(key, [])] + [float(v) for v in h2.get(key, [])]
    return merged


def train_transfer_backbone(
    backbone_name: str,
    dataset_dir: Optional[Path] = None,
    head_epochs: int = TRANSFER_HEAD_EPOCHS,
    finetune_epochs: int = TRANSFER_FINETUNE_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    fine_tune: bool = True,
) -> Dict[str, object]:
    """Train a transfer learning classifier (frozen head + optional fine-tuning)."""
    key = backbone_name.lower().strip()
    if key not in MODEL_FILES or key == "custom_cnn":
        raise ValueError("backbone_name must be one of: mobilenetv2, efficientnetb0, resnet50")

    ensure_project_dirs()
    runtime = configure_runtime()
    print(f"[{key}] Runtime: {runtime}")

    datasets = build_classification_datasets(
        dataset_dir=dataset_dir,
        model_type=key,
        batch_size=batch_size,
        augment_train=True,
    )

    model, base_model = build_transfer_model(key)
    model_path = CLASSIFICATION_MODELS_DIR / MODEL_FILES[key]

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=4,
            restore_best_weights=True,
            verbose=1,
        ),
        keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_accuracy",
            save_best_only=True,
            verbose=1,
        ),
        keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=1e-7,
            verbose=1,
        ),
    ]

    start_time = time.perf_counter()
    print(f"[{key}] Phase 1: Training classification head (frozen base)...")
    head_hist = model.fit(
        datasets["train"],
        validation_data=datasets["validation"],
        epochs=head_epochs,
        callbacks=callbacks,
        verbose=1,
    )

    merged_history = {k: [float(v) for v in vals] for k, vals in head_hist.history.items()}

    if fine_tune and finetune_epochs > 0:
        print(f"[{key}] Phase 2: Fine-tuning upper layers with low learning rate...")
        unfreeze_for_fine_tuning(model, base_model, unfreeze_last_n_layers=30)
        ft_hist = model.fit(
            datasets["train"],
            validation_data=datasets["validation"],
            epochs=finetune_epochs,
            callbacks=callbacks,
            verbose=1,
        )
        merged_history = _merge_histories(merged_history, ft_hist.history)

    training_time_sec = round(time.perf_counter() - start_time, 2)

    history_payload = {
        "model_key": key,
        "training_time_sec": training_time_sec,
        "epochs_ran": len(merged_history.get("loss", [])),
        "history": merged_history,
    }
    history_path = EVALUATION_REPORTS_DIR / f"{key}_history.json"
    with open(history_path, "w", encoding="utf-8") as fh:
        json.dump(history_payload, fh, indent=2)

    print(f"[{key}] Saved best model to {model_path} ({training_time_sec}s)")
    return history_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Transfer Learning models for Bird vs. Drone.")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["mobilenetv2", "efficientnetb0"],
        choices=["mobilenetv2", "efficientnetb0", "resnet50"],
        help="Backbones to train (default: mobilenetv2 efficientnetb0)",
    )
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--head-epochs", type=int, default=TRANSFER_HEAD_EPOCHS)
    parser.add_argument("--finetune-epochs", type=int, default=TRANSFER_FINETUNE_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--no-finetune", action="store_true")
    args = parser.parse_args()

    for backbone in args.models:
        train_transfer_backbone(
            backbone_name=backbone,
            dataset_dir=args.dataset_dir,
            head_epochs=args.head_epochs,
            finetune_epochs=args.finetune_epochs,
            batch_size=args.batch_size,
            fine_tune=not args.no_finetune,
        )
