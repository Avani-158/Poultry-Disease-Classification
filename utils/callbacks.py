"""
=========================================================
Callbacks
=========================================================
"""

import tensorflow as tf

from config import SAVED_MODELS_DIR
from config import RESULTS_DIR


def get_callbacks(model_name, preprocessing_name):

    # =====================================================
    # Model Save Folder
    # =====================================================

    model_folder = SAVED_MODELS_DIR / preprocessing_name.lower()
    model_folder.mkdir(parents=True, exist_ok=True)

    model_filename = f"{model_name.lower()}_{preprocessing_name.lower()}.keras"

    model_path = model_folder / model_filename

    # =====================================================
    # Results Folder
    # =====================================================

    result_folder = RESULTS_DIR / preprocessing_name.lower() / model_name.lower()
    result_folder.mkdir(parents=True, exist_ok=True)

    log_path = result_folder / "training_log.csv"

    # =====================================================
    # Callbacks
    # =====================================================

    callbacks = [

        # Save Best Model
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path,
            monitor="val_accuracy",
            save_best_only=True,
            mode="max",
            verbose=1
        ),

        # Early Stopping
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            verbose=1
        ),

        # Reduce Learning Rate
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=4,
            min_lr=1e-6,
            verbose=1
        ),

        # Training Log
        tf.keras.callbacks.CSVLogger(
            log_path
        )

    ]

    return callbacks