
"""
=========================================================
Research Visualization
=========================================================

Generates:
1. Training and validation accuracy plots.
2. Training and validation loss plots.
3. Raw confusion matrix heatmaps.
4. Normalized confusion matrix heatmaps.

All figures are saved at high resolution in run-specific
directories.
"""

import re

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import config


# =====================================================
# Validation and Directory Management
# =====================================================

def _validate_run_id(run_id):
    """Validate run ID before constructing filesystem paths."""

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string.")

    run_id = run_id.strip()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError(f"Invalid run ID: {run_id!r}")

    return run_id


def _get_result_folder(
    model_name,
    preprocessing_name,
    run_id,
):
    """Create and return the run-specific visualization directory."""

    if not isinstance(model_name, str):
        raise TypeError("model_name must be a string.")

    if not isinstance(preprocessing_name, str):
        raise TypeError("preprocessing_name must be a string.")

    model_name = model_name.strip().lower()
    preprocessing_name = preprocessing_name.strip().lower()
    run_id = _validate_run_id(run_id)

    if model_name not in config.MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name!r}")

    if preprocessing_name not in config.PREPROCESSING_NAMES:
        raise ValueError(
            f"Unknown preprocessing pipeline: {preprocessing_name!r}"
        )

    experiment_name = f"{model_name}_{preprocessing_name}"

    result_folder = (
        config.RESULTS_DIR
        / "experiments"
        / experiment_name
        / run_id
        / "visualizations"
    )

    result_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    return result_folder


# =====================================================
# Training History Validation
# =====================================================

def _validate_history(history):
    """Validate training history and return metric sequences."""

    if not hasattr(history, "history"):
        raise TypeError("history must be a Keras History object.")

    history_data = history.history

    required_metrics = [
        "accuracy",
        "val_accuracy",
        "loss",
        "val_loss",
    ]

    missing_metrics = [
        metric
        for metric in required_metrics
        if metric not in history_data
    ]

    if missing_metrics:
        raise ValueError(
            f"Missing training history metrics: {missing_metrics}"
        )

    metric_values = {}

    for metric in required_metrics:
        values = history_data[metric]

        if not isinstance(values, (list, tuple)):
            raise TypeError(
                f"History metric '{metric}' must be a sequence."
            )

        if not values:
            raise ValueError(
                f"History metric '{metric}' is empty."
            )

        values = np.asarray(values, dtype=np.float64)

        if values.ndim != 1 or not np.all(np.isfinite(values)):
            raise ValueError(
                f"History metric '{metric}' contains invalid values."
            )

        metric_values[metric] = values

    lengths = {
        len(values)
        for values in metric_values.values()
    }

    if len(lengths) != 1:
        raise ValueError(
            "Training history metric sequences have different lengths."
        )

    if np.any(metric_values["accuracy"] < 0) or np.any(
        metric_values["accuracy"] > 1
    ):
        raise ValueError("Training accuracy values must be between 0 and 1.")

    if np.any(metric_values["val_accuracy"] < 0) or np.any(
        metric_values["val_accuracy"] > 1
    ):
        raise ValueError(
            "Validation accuracy values must be between 0 and 1."
        )

    if np.any(metric_values["loss"] < 0) or np.any(
        metric_values["val_loss"] < 0
    ):
        raise ValueError("Loss values cannot be negative.")

    return metric_values


# =====================================================
# Training History Visualization
# =====================================================

def plot_training_history(
    history,
    model_name,
    preprocessing_name,
    run_id,
):
    """
    Plot training and validation accuracy and loss.

    Args:
        history:
            Keras History object.

        model_name:
            Model architecture name.

        preprocessing_name:
            Preprocessing pipeline name.

        run_id:
            Unique experiment run identifier.
    """

    metric_values = _validate_history(history)

    result_folder = _get_result_folder(
        model_name,
        preprocessing_name,
        run_id,
    )

    accuracy = metric_values["accuracy"]
    val_accuracy = metric_values["val_accuracy"]

    loss = metric_values["loss"]
    val_loss = metric_values["val_loss"]

    epochs = np.arange(1, len(accuracy) + 1)

    experiment_title = (
        f"{model_name.upper()} - "
        f"{preprocessing_name.capitalize()}"
    )

    # -------------------------------------------------
    # Accuracy Plot
    # -------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    try:
        ax.plot(
            epochs,
            accuracy,
            label="Training Accuracy",
            linewidth=2,
        )

        ax.plot(
            epochs,
            val_accuracy,
            label="Validation Accuracy",
            linewidth=2,
        )

        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Accuracy", fontsize=12)

        ax.set_title(
            f"{experiment_title}\nTraining and Validation Accuracy",
            fontsize=13,
            fontweight="bold",
        )

        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)

        ax.set_xlim(1, max(1, len(accuracy)))
        ax.set_ylim(0, 1.05)

        fig.tight_layout()

        fig.savefig(
            result_folder / "accuracy.png",
            dpi=300,
            bbox_inches="tight",
        )

    finally:
        plt.close(fig)

    # -------------------------------------------------
    # Loss Plot
    # -------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 6))

    try:
        ax.plot(
            epochs,
            loss,
            label="Training Loss",
            linewidth=2,
        )

        ax.plot(
            epochs,
            val_loss,
            label="Validation Loss",
            linewidth=2,
        )

        ax.set_xlabel("Epoch", fontsize=12)
        ax.set_ylabel("Loss", fontsize=12)

        ax.set_title(
            f"{experiment_title}\nTraining and Validation Loss",
            fontsize=13,
            fontweight="bold",
        )

        ax.legend()
        ax.grid(True, linestyle="--", alpha=0.5)

        ax.set_xlim(1, max(1, len(loss)))

        fig.tight_layout()

        fig.savefig(
            result_folder / "loss.png",
            dpi=300,
            bbox_inches="tight",
        )

    finally:
        plt.close(fig)

    print(f"Training plots saved to: {result_folder}")


# =====================================================
# Confusion Matrix Visualization
# =====================================================

def plot_confusion_matrix(
    cm,
    class_names,
    model_name,
    preprocessing_name,
    run_id,
):
    """
    Generate raw and normalized confusion matrix plots.

    Args:
        cm:
            Confusion matrix.

        class_names:
            Ordered class names.

        model_name:
            Model architecture name.

        preprocessing_name:
            Preprocessing pipeline name.

        run_id:
            Unique experiment run identifier.
    """

    cm = np.asarray(cm)

    if cm.ndim != 2 or cm.shape[0] != cm.shape[1]:
        raise ValueError(
            "Confusion matrix must be a square 2D array."
        )

    if not isinstance(class_names, (list, tuple)) or not class_names:
        raise ValueError("class_names must be a non-empty list or tuple.")

    if any(
        not isinstance(name, str) or not name.strip()
        for name in class_names
    ):
        raise ValueError("Class names must be non-empty strings.")

    if len(class_names) != cm.shape[0]:
        raise ValueError(
            "Number of class names must match confusion matrix dimensions."
        )

    if not np.issubdtype(cm.dtype, np.integer):
        if (
            not np.all(np.isfinite(cm))
            or not np.all(cm == np.floor(cm))
        ):
            raise ValueError(
                "Confusion matrix must contain finite integer counts."
            )

    if np.any(cm < 0):
        raise ValueError(
            "Confusion matrix cannot contain negative values."
        )

    if len(class_names) != config.NUM_CLASSES:
        raise ValueError(
            f"Expected {config.NUM_CLASSES} class names."
        )

    result_folder = _get_result_folder(
        model_name,
        preprocessing_name,
        run_id,
    )

    experiment_title = (
        f"{model_name.upper()} - "
        f"{preprocessing_name.capitalize()}"
    )

    # -------------------------------------------------
    # Raw Confusion Matrix
    # -------------------------------------------------

    fig, ax = plt.subplots(figsize=(9, 7))

    try:
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=0.5,
            cbar=True,
            ax=ax,
        )

        ax.set_xlabel("Predicted Class", fontsize=12)
        ax.set_ylabel("Actual Class", fontsize=12)

        ax.set_title(
            f"{experiment_title}\nConfusion Matrix",
            fontsize=13,
            fontweight="bold",
        )

        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", rotation=0)

        fig.tight_layout()

        fig.savefig(
            result_folder / "confusion_matrix.png",
            dpi=300,
            bbox_inches="tight",
        )

    finally:
        plt.close(fig)

    # -------------------------------------------------
    # Normalized Confusion Matrix
    # -------------------------------------------------

    row_totals = cm.sum(axis=1, keepdims=True)

    normalized_cm = np.divide(
        cm.astype(np.float64),
        row_totals,
        out=np.zeros_like(cm, dtype=np.float64),
        where=row_totals != 0,
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    try:
        sns.heatmap(
            normalized_cm,
            annot=True,
            fmt=".2f",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            linewidths=0.5,
            vmin=0,
            vmax=1,
            cbar=True,
            ax=ax,
        )

        ax.set_xlabel("Predicted Class", fontsize=12)
        ax.set_ylabel("Actual Class", fontsize=12)

        ax.set_title(
            f"{experiment_title}\nNormalized Confusion Matrix",
            fontsize=13,
            fontweight="bold",
        )

        ax.tick_params(axis="x", rotation=25)
        ax.tick_params(axis="y", rotation=0)

        fig.tight_layout()

        fig.savefig(
            result_folder / "confusion_matrix_normalized.png",
            dpi=300,
            bbox_inches="tight",
        )

    finally:
        plt.close(fig)

    print(f"Confusion matrix plots saved to: {result_folder}")
