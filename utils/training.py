
"""
=========================================================
Universal Training Engine
=========================================================

Project: Comparative Analysis of Deep Learning Models

Responsibilities
----------------
1. Validate model and experiment configuration.
2. Validate run identity and resume settings.
3. Compile the selected model.
4. Configure optimizer, loss and metrics.
5. Load run-specific callbacks.
6. Train using training and validation datasets.
7. Reconstruct complete training history from CSV.
8. Validate and return training history.

=========================================================
"""

import csv
import math
import numbers
import re
from pathlib import Path
from types import SimpleNamespace

import tensorflow as tf

import config
from utils.callbacks import get_callbacks


# =====================================================
# Run Configuration Validation
# =====================================================

def _validate_run_settings(run_id, resume):
    """Validate run ID and resume mode."""

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string.")

    run_id = run_id.strip()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError(f"Invalid run ID: {run_id!r}")

    if not isinstance(resume, bool):
        raise TypeError("resume must be a boolean.")

    return run_id


# =====================================================
# Configuration Validation
# =====================================================

def _validate_training_configuration():
    """Validate common training configuration values."""

    if (
        isinstance(config.EPOCHS, bool)
        or not isinstance(config.EPOCHS, int)
        or config.EPOCHS <= 0
    ):
        raise ValueError("config.EPOCHS must be a positive integer.")

    learning_rate = config.LEARNING_RATE

    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, numbers.Real)
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError(
            "config.LEARNING_RATE must be a finite positive number."
        )

    if (
        isinstance(config.BATCH_SIZE, bool)
        or not isinstance(config.BATCH_SIZE, int)
        or config.BATCH_SIZE <= 0
    ):
        raise ValueError("config.BATCH_SIZE must be a positive integer.")


# =====================================================
# Experiment Input Validation
# =====================================================

def _validate_experiment_inputs(
    model,
    train_ds,
    val_ds,
    model_name,
    preprocessing_name,
):
    """Validate all inputs before starting an experiment."""

    if model is None:
        raise ValueError("Cannot train an empty model.")

    if not isinstance(model, tf.keras.Model):
        raise TypeError("model must be a tf.keras.Model instance.")

    if train_ds is None:
        raise ValueError("Training dataset is missing.")

    if val_ds is None:
        raise ValueError("Validation dataset is missing.")

    if not isinstance(train_ds, tf.data.Dataset):
        raise TypeError("train_ds must be a tf.data.Dataset.")

    if not isinstance(val_ds, tf.data.Dataset):
        raise TypeError("val_ds must be a tf.data.Dataset.")

    if not isinstance(model_name, str):
        raise TypeError("model_name must be a string.")

    if not isinstance(preprocessing_name, str):
        raise TypeError("preprocessing_name must be a string.")

    model_name = model_name.strip().lower()
    preprocessing_name = preprocessing_name.strip().lower()

    if not model_name:
        raise ValueError("model_name cannot be empty.")

    if not preprocessing_name:
        raise ValueError("preprocessing_name cannot be empty.")

    if model_name not in config.MODEL_NAMES:
        raise ValueError(f"Unknown model name: '{model_name}'.")

    if preprocessing_name not in config.PREPROCESSING_NAMES:
        raise ValueError(
            f"Unknown preprocessing pipeline: '{preprocessing_name}'."
        )

    output_shape = model.output_shape

    if isinstance(output_shape, list):
        raise ValueError("Multiple model outputs are not supported.")

    if not output_shape or output_shape[-1] != config.NUM_CLASSES:
        raise ValueError(
            f"Model output must contain {config.NUM_CLASSES} "
            "classification units."
        )

    _validate_training_configuration()

    return model_name, preprocessing_name


# =====================================================
# Model Compilation
# =====================================================

def compile_model(model):
    """
    Compile a classification model using common settings.

    Uses:
    - Adam optimizer
    - Sparse categorical cross-entropy
    - Sparse categorical accuracy

    Models produce softmax probabilities, so from_logits=False.
    """

    if model is None:
        raise ValueError("Cannot compile an empty model.")

    if not isinstance(model, tf.keras.Model):
        raise TypeError("model must be a tf.keras.Model instance.")

    _validate_training_configuration()

    model.compile(
        optimizer=tf.keras.optimizers.Adam(
            learning_rate=config.LEARNING_RATE
        ),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(
            from_logits=False
        ),
        metrics=[
            tf.keras.metrics.SparseCategoricalAccuracy(name="accuracy")
        ],
    )

    return model


# =====================================================
# Callback Validation
# =====================================================

def _get_validated_callbacks(
    model_name,
    preprocessing_name,
    run_id,
    resume,
):
    """Load and validate callbacks for a specific run."""

    callbacks = get_callbacks(
        model_name=model_name,
        preprocessing_name=preprocessing_name,
        run_id=run_id,
        resume=resume,
    )

    if callbacks is None:
        callbacks = []

    if not isinstance(callbacks, (list, tuple)):
        raise TypeError(
            "get_callbacks() must return a list or tuple."
        )

    validated_callbacks = []

    for callback in callbacks:
        if not isinstance(callback, tf.keras.callbacks.Callback):
            raise TypeError(
                "Invalid callback returned by get_callbacks(): "
                f"{type(callback).__name__}"
            )

        validated_callbacks.append(callback)

    return validated_callbacks


# =====================================================
# Training Log Path
# =====================================================

def _get_training_log_path(
    model_name,
    preprocessing_name,
    run_id,
):
    """Return the CSV log path for a specific experiment run."""

    experiment_name = f"{model_name}_{preprocessing_name}"

    return (
        config.RESULTS_DIR
        / "experiments"
        / experiment_name
        / run_id
        / "logs"
        / "training_log.csv"
    )


# =====================================================
# Complete History Reconstruction
# =====================================================

def _load_complete_training_history(log_path):
    """
    Reconstruct complete training history from CSVLogger output.

    This is important because model.fit() after recovery may
    return only the epochs completed during the resumed fit.

    Returns:
        History-like object with:
        - history: dictionary of metric lists
        - epoch: list of completed epoch indices
    """

    log_path = Path(log_path)

    if not log_path.is_file():
        raise FileNotFoundError(
            f"Training log does not exist: {log_path}"
        )

    required_metrics = [
        "loss",
        "accuracy",
        "val_loss",
        "val_accuracy",
    ]

    history_data = {
        metric: []
        for metric in required_metrics
    }

    epochs = []

    with log_path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise RuntimeError("Training CSV has no header.")

        missing_columns = [
            column
            for column in ["epoch", *required_metrics]
            if column not in reader.fieldnames
        ]

        if missing_columns:
            raise RuntimeError(
                "Training CSV is missing required columns: "
                f"{missing_columns}"
            )

        for row_number, row in enumerate(reader, start=2):

            try:
                epoch_value = float(row["epoch"])

                if not math.isfinite(epoch_value):
                    raise ValueError("Non-finite epoch value.")

                if not epoch_value.is_integer():
                    raise ValueError("Epoch value must be an integer.")

                epoch = int(epoch_value)

                metric_values = {}

                for metric in required_metrics:
                    value = float(row[metric])

                    if not math.isfinite(value):
                        raise ValueError(
                            f"Non-finite value for {metric}."
                        )

                    metric_values[metric] = value

            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"Invalid training log row {row_number}: {exc}"
                ) from exc

            epochs.append(epoch)

            for metric in required_metrics:
                history_data[metric].append(
                    metric_values[metric]
                )

    if not epochs:
        raise RuntimeError("Training CSV contains no completed epochs.")

    if len(epochs) != len(set(epochs)):
        raise RuntimeError(
            "Training CSV contains duplicate epoch entries. "
            "Do not silently merge an inconsistent recovery log."
        )

    if epochs != sorted(epochs):
        raise RuntimeError(
            "Training CSV epochs are not in chronological order."
        )

    if epochs[0] != 0:
        raise RuntimeError(
            f"Training history must begin at epoch 0, got {epochs[0]}."
        )

    expected_epochs = list(range(epochs[-1] + 1))

    if epochs != expected_epochs:
        raise RuntimeError(
            "Training CSV contains missing epochs. "
            f"Recorded: {epochs}; expected: {expected_epochs}"
        )

    return SimpleNamespace(
        history=history_data,
        epoch=epochs,
    )


# =====================================================
# Training History Validation
# =====================================================

def _validate_training_history(history, model_name):
    """Validate that training produced complete, finite metrics."""

    if history is None:
        raise RuntimeError(
            f"Training returned no history for '{model_name}'."
        )

    if not history.history:
        raise RuntimeError(
            f"Training produced empty history for '{model_name}'."
        )

    required_metrics = [
        "loss",
        "accuracy",
        "val_loss",
        "val_accuracy",
    ]

    missing_metrics = [
        metric
        for metric in required_metrics
        if metric not in history.history
    ]

    if missing_metrics:
        raise RuntimeError(
            f"Training history for '{model_name}' is missing "
            f"metrics: {missing_metrics}"
        )

    if not history.epoch:
        raise RuntimeError(
            f"No epochs were completed for '{model_name}'."
        )

    history_length = len(history.epoch)

    for metric in required_metrics:
        values = history.history[metric]

        if not values:
            raise RuntimeError(
                f"Training history metric '{metric}' is empty."
            )

        if len(values) != history_length:
            raise RuntimeError(
                f"Metric '{metric}' has {len(values)} values, "
                f"but history contains {history_length} epochs."
            )

        for epoch_index, value in enumerate(values):
            if (
                isinstance(value, bool)
                or not isinstance(value, numbers.Real)
                or not math.isfinite(value)
            ):
                raise RuntimeError(
                    f"Invalid value for '{metric}' at history "
                    f"index {epoch_index}: {value!r}"
                )

    for metric in ("accuracy", "val_accuracy"):
        for value in history.history[metric]:
            if not 0.0 <= value <= 1.0:
                raise RuntimeError(
                    f"Metric '{metric}' must be between 0 and 1."
                )

    for metric in ("loss", "val_loss"):
        for value in history.history[metric]:
            if value < 0:
                raise RuntimeError(
                    f"Metric '{metric}' cannot be negative."
                )

    return True


# =====================================================
# Model Training
# =====================================================

def train_model(
    model,
    train_ds,
    val_ds,
    model_name,
    preprocessing_name,
    run_id,
    resume=False,
):
    """
    Train a model using supplied datasets and run-specific callbacks.

    Parameters
    ----------
    model : tf.keras.Model
        Model to train.

    train_ds : tf.data.Dataset
        Training dataset.

    val_ds : tf.data.Dataset
        Validation dataset.

    model_name : str
        Registered model identifier.

    preprocessing_name : str
        Preprocessing pipeline identifier.

    run_id : str
        Unique identifier for this experiment run.

    resume : bool
        Whether this run is explicitly being resumed.

    Returns
    -------
    SimpleNamespace
        Complete training history reconstructed from the CSV log.
    """

    # -------------------------------------------------
    # Validate run settings and inputs
    # -------------------------------------------------

    run_id = _validate_run_settings(run_id, resume)

    model_name, preprocessing_name = _validate_experiment_inputs(
        model,
        train_ds,
        val_ds,
        model_name,
        preprocessing_name,
    )

    print("\n" + "=" * 65)
    print("MODEL TRAINING")
    print("=" * 65)

    print(f"Run ID         : {run_id}")
    print(f"Run mode       : {'RESUME' if resume else 'FRESH'}")
    print(f"Model          : {model_name}")
    print(f"Preprocessing  : {preprocessing_name}")
    print(f"Epochs         : {config.EPOCHS}")
    print(f"Learning rate  : {config.LEARNING_RATE}")
    print(f"Batch size     : {config.BATCH_SIZE}")

    # -------------------------------------------------
    # Compile model
    # -------------------------------------------------

    print("\nCompiling model...")

    compile_model(model)

    # -------------------------------------------------
    # Configure callbacks
    # -------------------------------------------------

    print("Loading run-specific training callbacks...")

    callbacks = _get_validated_callbacks(
        model_name=model_name,
        preprocessing_name=preprocessing_name,
        run_id=run_id,
        resume=resume,
    )

    print(f"Callbacks loaded: {len(callbacks)}")

    # -------------------------------------------------
    # Train model
    # -------------------------------------------------

    print("\nStarting model training...\n")

    # BackupAndRestore manages recovery of the interrupted
    # fit state, including the epoch position.
    #
    # Do not manually set initial_epoch here. Doing so without
    # checking the restored training state could skip epochs.

    model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=config.EPOCHS,
        callbacks=callbacks,
        verbose=1,
    )

    # -------------------------------------------------
    # Reconstruct complete training history
    # -------------------------------------------------

    log_path = _get_training_log_path(
        model_name=model_name,
        preprocessing_name=preprocessing_name,
        run_id=run_id,
    )

    history = _load_complete_training_history(log_path)

    _validate_training_history(history, model_name)

    # -------------------------------------------------
    # Training Summary
    # -------------------------------------------------

    print("\n" + "=" * 65)
    print("TRAINING COMPLETED")
    print("=" * 65)

    print(f"Run ID          : {run_id}")
    print(f"Completed epochs: {len(history.epoch)}")
    print(f"Final train loss: {history.history['loss'][-1]:.4f}")
    print(f"Final val loss  : {history.history['val_loss'][-1]:.4f}")
    print(f"Final train acc : {history.history['accuracy'][-1]:.4f}")
    print(f"Final val acc   : {history.history['val_accuracy'][-1]:.4f}")

    return history
