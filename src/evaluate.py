"""Model evaluation, confusion matrix generation, and model comparison."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from tensorflow import keras

from src.config import (
    CHARTS_DIR,
    CLASSIFICATION_MODELS_DIR,
    CLASS_NAMES,
    CONFUSION_MATRICES_DIR,
    DEFAULT_BATCH_SIZE,
    EVALUATION_REPORTS_DIR,
    MODEL_DISPLAY_NAMES,
    MODEL_FILES,
    configure_runtime,
    ensure_project_dirs,
)
from src.data_loader import build_classification_datasets


def plot_training_history(model_key: str, history_dict: Dict[str, List[float]], save_path: Path) -> None:
    """Generate and save training vs. validation accuracy and loss curves."""
    acc = history_dict.get("accuracy", [])
    val_acc = history_dict.get("val_accuracy", [])
    loss = history_dict.get("loss", [])
    val_loss = history_dict.get("val_loss", [])

    if not loss:
        return

    epochs_range = range(1, len(loss) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(epochs_range, acc, label="Train Accuracy", marker="o", markersize=3)
    axes[0].plot(epochs_range, val_acc, label="Validation Accuracy", marker="o", markersize=3)
    axes[0].set_title(f"{MODEL_DISPLAY_NAMES.get(model_key, model_key)} - Accuracy")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs_range, loss, label="Train Loss", marker="o", markersize=3)
    axes[1].plot(epochs_range, val_loss, label="Validation Loss", marker="o", markersize=3)
    axes[1].set_title(f"{MODEL_DISPLAY_NAMES.get(model_key, model_key)} - Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_confusion_matrix(model_key: str, cm: np.ndarray, save_path: Path) -> None:
    """Generate and save a confusion matrix heatmap."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[c.capitalize() for c in CLASS_NAMES],
        yticklabels=[c.capitalize() for c in CLASS_NAMES],
        ax=ax,
    )
    ax.set_title(f"{MODEL_DISPLAY_NAMES.get(model_key, model_key)} - Confusion Matrix")
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def evaluate_all_trained_models(
    dataset_dir: Optional[Path] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
) -> pd.DataFrame:
    """Evaluate every trained classification model found on disk using the untouched test split."""
    ensure_project_dirs()
    configure_runtime()

    rows: List[Dict[str, object]] = []
    detailed_reports: Dict[str, object] = {}

    for model_key, filename in MODEL_FILES.items():
        model_path = CLASSIFICATION_MODELS_DIR / filename
        if not model_path.exists():
            continue

        datasets = build_classification_datasets(
            dataset_dir=dataset_dir,
            model_type=model_key,
            batch_size=batch_size,
            augment_train=False,
        )
        test_ds = datasets["test"]

        model = keras.models.load_model(model_path)

        y_true_list: List[np.ndarray] = []
        y_prob_list: List[np.ndarray] = []

        infer_start = time.perf_counter()
        for batch_x, batch_y in test_ds:
            probs = model.predict(batch_x, verbose=0).reshape(-1)
            y_prob_list.append(probs)
            y_true_list.append(batch_y.numpy().astype(int).reshape(-1))
        total_infer_sec = time.perf_counter() - infer_start

        y_true = np.concatenate(y_true_list)
        y_prob = np.concatenate(y_prob_list)
        y_pred = (y_prob >= 0.5).astype(int)

        acc = float(accuracy_score(y_true, y_pred))
        prec = float(precision_score(y_true, y_pred, zero_division=0))
        rec = float(recall_score(y_true, y_pred, zero_division=0))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        cm = confusion_matrix(y_true, y_pred)
        report = classification_report(
            y_true,
            y_pred,
            target_names=[c.capitalize() for c in CLASS_NAMES],
            output_dict=True,
            zero_division=0,
        )

        # Load training time & history if available
        history_path = EVALUATION_REPORTS_DIR / f"{model_key}_history.json"
        training_time = None
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as fh:
                hist_json = json.load(fh)
            training_time = hist_json.get("training_time_sec")
            plot_training_history(
                model_key,
                hist_json.get("history", {}),
                CHARTS_DIR / f"{model_key}_training_history.png",
            )

        plot_confusion_matrix(model_key, cm, CONFUSION_MATRICES_DIR / f"{model_key}_confusion_matrix.png")

        model_size_mb = round(model_path.stat().st_size / (1024 * 1024), 2)
        ms_per_image = round((total_infer_sec / max(len(y_true), 1)) * 1000.0, 2)

        rows.append(
            {
                "model_key": model_key,
                "Model": MODEL_DISPLAY_NAMES.get(model_key, model_key),
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1-score": round(f1, 4),
                "Training Time (s)": training_time if training_time is not None else "N/A",
                "Inference (ms/img)": ms_per_image,
                "Model Size (MB)": model_size_mb,
            }
        )
        detailed_reports[model_key] = {
            "confusion_matrix": cm.tolist(),
            "classification_report": report,
            "test_samples": int(len(y_true)),
        }

    if not rows:
        print("No trained classification models found in models/classification/.")
        return pd.DataFrame()

    df = pd.DataFrame(rows).sort_values(by="F1-score", ascending=False).reset_index(drop=True)
    csv_path = EVALUATION_REPORTS_DIR / "model_comparison.csv"
    df.to_csv(csv_path, index=False)

    summary_path = EVALUATION_REPORTS_DIR / "evaluation_summary.json"
    with open(summary_path, "w", encoding="utf-8") as fh:
        json.dump(detailed_reports, fh, indent=2)

    # Save comparison bar chart
    fig, ax = plt.subplots(figsize=(8, 4.5))
    metrics_to_plot = df.set_index("Model")[["Accuracy", "Precision", "Recall", "F1-score"]]
    metrics_to_plot.plot(kind="bar", ax=ax, ylim=(0, 1.05))
    ax.set_title("Classification Model Performance Comparison (Test Set)")
    ax.set_ylabel("Score")
    ax.set_xticklabels(ax.get_xticklabels(), rotation=15, ha="right")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    fig.savefig(CHARTS_DIR / "model_comparison.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(df.to_string(index=False))
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate all trained classification models.")
    parser.add_argument("--dataset-dir", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    args = parser.parse_args()

    evaluate_all_trained_models(dataset_dir=args.dataset_dir, batch_size=args.batch_size)
