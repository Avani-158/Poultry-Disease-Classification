"""
=========================================================
Experiment Runner
=========================================================
"""

from utils.dataset_builder import load_datasets
from utils.training import train_model
from utils.evaluation import evaluate_model
from utils.visualization import (
    plot_training_history,
    plot_confusion_matrix
)


def run_experiment(
        model,
        preprocessing,
        model_name,
        preprocessing_name
):

    train_ds, val_ds, test_ds, class_names = load_datasets(
        preprocessing
    )

    history = train_model(
        model,
        train_ds,
        val_ds,
        model_name,
        preprocessing_name
    )

    metrics, cm = evaluate_model(
        model,
        test_ds,
        class_names,
        model_name,
        preprocessing_name
    )

    plot_training_history(
        history,
        model_name,
        preprocessing_name
    )

    plot_confusion_matrix(
        cm,
        class_names,
        model_name,
        preprocessing_name
    )

    return metrics