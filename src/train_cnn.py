"""Training script for the Custom CNN aerial image classifier."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Optional

from tensorflow import keras

from src.config import (
    CLASSIFICATION_MODELS_DIR,
    CNN_EPOCHS,
    DEFAULT_BATCH_SIZE,
    EVALUATION_REPORTS_DIR,
    MODEL_FILES,
    configure_runtime,
    ensure_project_dirs,
)
from src.data_loader import build_classification_datasets
from src.model_builder import build_custom_cnn


def train_custom_cnn(
    dataset_dir: Optional[Path] = None,
    epochs: int = CNN_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> Dict[str, object]:
    """Train the Custom CNN model and save best weights and training history."""
    ensure_project_dirs()
    runtime = configure_runtime()
    print(f"Runtime: {runtime}")

    datasets = build_classification_datasets(
        dataset_dir=dataset_dir,
        model_type="custom_cnn",
        batch_size=batch_size,
        augment_train=True,
    )

    model = build_custom_cnn()
    model_path = CLASSIFICATION_MODELS_DIR / MODEL_FILES["custom_cnn"]

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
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
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
    ]

    start_time = time.perf_counter()
    history = model.fit(
        datasets["train"],
        validation_data=datasets["validation"],
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )
    training_time_sec = round(time.perf_counter() - start_time, 2)

    history_payload = {
        "model_key": "custom_cnn",
        "training_time_sec": training_time_sec,
        "epochs_ran": len(history.history.get("loss", [])),
        "history": {k: [float(v) for v in vals] for k, vals in history.history.items()},
    }
    history_path = EVALUATION_REPORTS_DIR / "custom_cnn_history.json"
    with open(history_path, "w", encoding="utf-8") as fh:
        json.dump(history_payload, fh, indent=2)

    print(f"Saved best Custom CNN model to {model_path} ({training_time_sec}s)")
    return history_payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Custom CNN for Bird vs. Drone classification.")
    parser.add_argument("--dataset-dir", type=Path, default=None, help="Optional path to classification_dataset")
    parser.add_argument("--epochs", type=int, default=CNN_EPOCHS, help="Maximum training epochs")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size")
    args = parser.parse_args()

    train_custom_cnn(dataset_dir=args.dataset_dir, epochs=args.epochs, batch_size=args.batch_size)
