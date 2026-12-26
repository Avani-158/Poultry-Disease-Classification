
"""
=========================================================
Model Evaluation
=========================================================

Evaluates trained models using:
1. Accuracy
2. Macro precision, recall and F1-score
3. Weighted precision, recall and F1-score
4. Per-class classification metrics
5. Confusion matrix
6. Inference latency
7. Inference throughput

Saves run-specific evaluation results for comparison
across all model/preprocessing experiments.

Inference timing measures model execution only. Dataset
decoding and preprocessing are excluded.
"""

import csv
import json
import math
import os
import re
import time
from pathlib import Path

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)

import config


# =====================================================
# Input Validation
# =====================================================

def _validate_run_id(run_id):
    """Validate run ID before constructing output paths."""

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string.")

    run_id = run_id.strip()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError(f"Invalid run_id: {run_id!r}")

    return run_id


def _validate_evaluation_inputs(
    model,
    test_ds,
    class_names,
    model_name,
    preprocessing_name,
):
    """Validate model, dataset and experiment identifiers."""

    if model is None:
        raise ValueError("Cannot evaluate an empty model.")

    if not callable(model):
        raise TypeError("model must be callable.")

    if test_ds is None:
        raise ValueError("Test dataset is missing.")

    if not isinstance(class_names, (list, tuple)) or not class_names:
        raise ValueError("class_names must be a non-empty list or tuple.")

    if any(
        not isinstance(name, str) or not name.strip()
        for name in class_names
    ):
        raise ValueError("Every class name must be a non-empty string.")

    class_names = [name.strip() for name in class_names]

    if len(set(class_names)) != len(class_names):
        raise ValueError("Class names must be unique.")

    if len(class_names) != config.NUM_CLASSES:
        raise ValueError(
            f"Expected {config.NUM_CLASSES} classes, "
            f"received {len(class_names)}."
        )

    if not isinstance(model_name, str):
        raise TypeError("model_name must be a string.")

    if not isinstance(preprocessing_name, str):
        raise TypeError("preprocessing_name must be a string.")

    model_name = model_name.strip().lower()
    preprocessing_name = preprocessing_name.strip().lower()

    if model_name not in config.MODEL_NAMES:
        raise ValueError(f"Unknown model: {model_name!r}")

    if preprocessing_name not in config.PREPROCESSING_NAMES:
        raise ValueError(
            f"Unknown preprocessing pipeline: {preprocessing_name!r}"
        )

    return class_names, model_name, preprocessing_name


# =====================================================
# Prediction Validation
# =====================================================

def _validate_predictions(predictions, batch_size, num_classes):
    """Validate model output before calculating predictions."""

    predictions = np.asarray(predictions)

    expected_shape = (batch_size, num_classes)

    if predictions.shape != expected_shape:
        raise ValueError(
            f"Unexpected prediction shape: {predictions.shape}. "
            f"Expected {expected_shape}."
        )

    if not np.all(np.isfinite(predictions)):
        raise ValueError(
            "Model predictions contain NaN or infinite values."
        )

    return predictions


# =====================================================
# Atomic File Writing
# =====================================================

def _atomic_json_write(file_path, data):
    """Write JSON atomically and reject NaN/infinite values."""

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = file_path.with_suffix(
        file_path.suffix + ".tmp"
    )

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )
        file.flush()
        os.fsync(file.fileno())

    os.replace(temporary_path, file_path)


def _atomic_text_write(file_path, content):
    """Write text atomically."""

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = file_path.with_suffix(
        file_path.suffix + ".tmp"
    )

    with temporary_path.open("w", encoding="utf-8") as file:
        file.write(content)
        file.flush()
        os.fsync(file.fileno())

    os.replace(temporary_path, file_path)


def _save_confusion_matrix(file_path, cm, class_names):
    """Save confusion matrix as CSV atomically."""

    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = file_path.with_suffix(
        file_path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:

        writer = csv.writer(file)

        writer.writerow(
            ["Actual / Predicted"] + class_names
        )

        for class_name, row in zip(class_names, cm):
            writer.writerow(
                [class_name] + row.tolist()
            )

        file.flush()
        os.fsync(file.fileno())

    os.replace(temporary_path, file_path)


# =====================================================
# Model Evaluation
# =====================================================

def evaluate_model(
    model,
    test_ds,
    class_names,
    model_name,
    preprocessing_name,
    run_id,
):
    """
    Evaluate a trained model on the independent test dataset.

    The caller must supply the selected best-validation checkpoint.

    Returns:
        metrics: Dictionary containing evaluation metrics.
        cm: Confusion matrix as a NumPy array.
    """

    # -------------------------------------------------
    # Validate inputs
    # -------------------------------------------------

    run_id = _validate_run_id(run_id)

    (
        class_names,
        model_name,
        preprocessing_name,
    ) = _validate_evaluation_inputs(
        model,
        test_ds,
        class_names,
        model_name,
        preprocessing_name,
    )

    num_classes = len(class_names)

    y_true = []
    y_pred = []

    total_inference_time = 0.0
    total_samples = 0
    batch_count = 0

    print("\nEvaluating Model...")
    print(f"Run ID: {run_id}")
    print(f"Model: {model_name}")
    print(f"Preprocessing: {preprocessing_name}")

    # -------------------------------------------------
    # Warm-up
    # -------------------------------------------------

    # Warm-up is excluded from measured inference time.
    # A fresh iterator is used for actual evaluation.

    try:
        first_batch = next(iter(test_ds))
    except StopIteration as exc:
        raise ValueError("The test dataset is empty.") from exc

    warmup_images, _ = first_batch

    warmup_output = model(
        warmup_images,
        training=False,
    )

    # Synchronize TensorFlow execution.
    _ = warmup_output.numpy()

    del warmup_output
    del warmup_images
    del first_batch

    # -------------------------------------------------
    # Model Inference
    # -------------------------------------------------

    for images, labels in test_ds:

        true_classes = np.asarray(
            labels.numpy()
        ).reshape(-1)

        if true_classes.size == 0:
            continue

        if (
            np.any(true_classes < 0)
            or np.any(true_classes >= num_classes)
        ):
            raise ValueError(
                "Test labels contain values outside "
                "the expected class range."
            )

        start_time = time.perf_counter()

        predictions = model(
            images,
            training=False,
        )

        # Synchronize asynchronous TensorFlow execution.
        predictions = predictions.numpy()

        end_time = time.perf_counter()

        batch_time = end_time - start_time

        if not math.isfinite(batch_time) or batch_time < 0:
            raise RuntimeError(
                "Invalid inference timing measurement."
            )

        predictions = _validate_predictions(
            predictions,
            batch_size=len(true_classes),
            num_classes=num_classes,
        )

        predicted_classes = np.argmax(
            predictions,
            axis=1,
        )

        y_true.extend(
            true_classes.astype(np.int64).tolist()
        )

        y_pred.extend(
            predicted_classes.astype(np.int64).tolist()
        )

        total_samples += len(true_classes)
        total_inference_time += batch_time
        batch_count += 1

    # -------------------------------------------------
    # Validate Collected Predictions
    # -------------------------------------------------

    if total_samples == 0 or batch_count == 0:
        raise ValueError(
            "No test samples were evaluated."
        )

    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    if len(y_true) != len(y_pred):
        raise RuntimeError(
            "Collected prediction count does not match label count."
        )

    # Require every configured class to be represented.
    observed_classes = set(
        np.unique(y_true).tolist()
    )

    if observed_classes != set(range(num_classes)):
        raise ValueError(
            "The test set does not contain every configured class. "
            f"Observed class indices: {sorted(observed_classes)}."
        )

    # -------------------------------------------------
    # Classification Metrics
    # -------------------------------------------------

    labels = list(range(num_classes))

    accuracy = accuracy_score(
        y_true,
        y_pred,
    )

    macro_precision = precision_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    macro_recall = recall_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    macro_f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="macro",
        zero_division=0,
    )

    weighted_precision = precision_score(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    weighted_recall = recall_score(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    weighted_f1 = f1_score(
        y_true,
        y_pred,
        labels=labels,
        average="weighted",
        zero_division=0,
    )

    # -------------------------------------------------
    # Confusion Matrix
    # -------------------------------------------------

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    # -------------------------------------------------
    # Detailed Classification Report
    # -------------------------------------------------

    report = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        zero_division=0,
        digits=4,
    )

    report_dict = classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=class_names,
        zero_division=0,
        output_dict=True,
    )

    # -------------------------------------------------
    # Inference Performance
    # -------------------------------------------------

    average_batch_latency = (
        total_inference_time / batch_count
    )

    average_inference_latency = (
        total_inference_time / total_samples
    )

    throughput = (
        total_samples / total_inference_time
        if total_inference_time > 0
        else 0.0
    )

    # -------------------------------------------------
    # Compile Metrics
    # -------------------------------------------------

    metrics = {
        "run_id": run_id,
        "model": model_name,
        "preprocessing": preprocessing_name,
        "class_names": class_names,

        "accuracy": float(accuracy),

        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),

        "weighted_precision": float(weighted_precision),
        "weighted_recall": float(weighted_recall),
        "weighted_f1": float(weighted_f1),

        "test_samples": int(total_samples),
        "inference_batches": int(batch_count),

        "total_inference_time_seconds": float(
            total_inference_time
        ),

        "average_batch_latency_milliseconds": float(
            average_batch_latency * 1000
        ),

        "average_inference_latency_milliseconds_per_image": float(
            average_inference_latency * 1000
        ),

        "inference_throughput_images_per_second": float(
            throughput
        ),
    }

    # Reject non-finite floating-point metrics.
    for metric_name, value in metrics.items():

        if (
            isinstance(value, float)
            and not math.isfinite(value)
        ):
            raise ValueError(
                f"Metric {metric_name} is not finite: {value}"
            )

    # -------------------------------------------------
    # Save Run-Specific Results
    # -------------------------------------------------

    experiment_name = (
        f"{model_name}_{preprocessing_name}"
    )

    result_folder = (
        config.RESULTS_DIR
        / "experiments"
        / experiment_name
        / run_id
        / "evaluation"
    )

    result_folder.mkdir(
        parents=True,
        exist_ok=True,
    )

    _atomic_json_write(
        result_folder / "metrics.json",
        metrics,
    )

    _atomic_text_write(
        result_folder / "classification_report.txt",
        report,
    )

    _atomic_json_write(
        result_folder / "classification_report.json",
        report_dict,
    )

    _save_confusion_matrix(
        result_folder / "confusion_matrix.csv",
        cm,
        class_names,
    )

    # -------------------------------------------------
    # Display Results
    # -------------------------------------------------

    print("\nClassification Report:\n")
    print(report)

    print("\nEvaluation Metrics:")

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value}")

    print("\nConfusion Matrix:")
    print(cm)

    print(
        f"\nResults saved to: {result_folder}"
    )

    return metrics, cm
