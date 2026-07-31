"""
=========================================================
Visualization
=========================================================
"""

import matplotlib.pyplot as plt
import seaborn as sns

from config import RESULTS_DIR


def plot_training_history(
        history,
        model_name,
        preprocessing_name
):

    result_folder = RESULTS_DIR / preprocessing_name.lower() / model_name.lower()

    result_folder.mkdir(parents=True, exist_ok=True)

    # Accuracy

    plt.figure(figsize=(8,5))

    plt.plot(history.history["accuracy"], label="Training")

    plt.plot(history.history["val_accuracy"], label="Validation")

    plt.xlabel("Epoch")

    plt.ylabel("Accuracy")

    plt.title(f"{model_name} Accuracy")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(result_folder / "accuracy.png", dpi=300)

    plt.close()

    # Loss

    plt.figure(figsize=(8,5))

    plt.plot(history.history["loss"], label="Training")

    plt.plot(history.history["val_loss"], label="Validation")

    plt.xlabel("Epoch")

    plt.ylabel("Loss")

    plt.title(f"{model_name} Loss")

    plt.legend()

    plt.grid(True)

    plt.tight_layout()

    plt.savefig(result_folder / "loss.png", dpi=300)

    plt.close()


def plot_confusion_matrix(
        cm,
        class_names,
        model_name,
        preprocessing_name
):

    result_folder = RESULTS_DIR / preprocessing_name.lower() / model_name.lower()

    result_folder.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8,6))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names
    )

    plt.xlabel("Predicted")

    plt.ylabel("Actual")

    plt.title(f"{model_name} Confusion Matrix")

    plt.tight_layout()

    plt.savefig(result_folder / "confusion_matrix.png", dpi=300)

    plt.close()