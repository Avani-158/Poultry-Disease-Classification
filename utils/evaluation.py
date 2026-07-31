"""
=========================================================
Evaluation
=========================================================
"""

import json
from pathlib import Path

import numpy as np

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from config import RESULTS_DIR


def evaluate_model(
        model,
        test_ds,
        class_names,
        model_name,
        preprocessing_name
):

    y_true = []
    y_pred = []

    print("\nEvaluating Model...\n")

    for images, labels in test_ds:

        predictions = model.predict(images, verbose=0)

        predictions = np.argmax(predictions, axis=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predictions)

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true,
        y_pred,
        average="weighted"
    )

    recall = recall_score(
        y_true,
        y_pred,
        average="weighted"
    )

    f1 = f1_score(
        y_true,
        y_pred,
        average="weighted"
    )

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names
    )

    # =====================================================
    # Save Results
    # =====================================================

    result_folder = RESULTS_DIR / preprocessing_name.lower() / model_name.lower()

    result_folder.mkdir(parents=True, exist_ok=True)

    metrics = {

        "Accuracy": float(accuracy),
        "Precision": float(precision),
        "Recall": float(recall),
        "F1 Score": float(f1)

    }

    with open(result_folder / "metrics.json", "w") as f:

        json.dump(metrics, f, indent=4)

    with open(result_folder / "classification_report.txt", "w") as f:

        f.write(report)

    print(report)

    

    return metrics, cm