
"""
=========================================================
Experiment Runner
=========================================================

Project : Comparative Analysis of Deep Learning Models

Purpose:
    Coordinate dataset loading, model training,
    checkpoint selection, evaluation and visualization.

Features:
    - Unique run identification.
    - Fresh and guarded resume execution.
    - Persistent experiment configuration.
    - Dataset manifest fingerprint validation.
    - Run status and failure tracking.
    - Stage-aware experiment recovery.
    - Evaluation using the best saved checkpoint.
    - Run-specific evaluation and visualization artifacts.
    - Atomic metadata and metrics persistence.
"""

import hashlib
import json
import math
import os
import re
import time

from datetime import datetime, timezone
from pathlib import Path

import tensorflow as tf

import config

from utils.dataset_builder import load_datasets

from utils.training import (
    train_model,
    _get_training_log_path,
    _load_complete_training_history,
    _validate_training_history,
)

from utils.evaluation import evaluate_model

from utils.visualization import (
    plot_training_history,
    plot_confusion_matrix,
)


# =====================================================
# Run Validation
# =====================================================

def _validate_run_settings(run_id, resume):
    """Validate experiment run identity and execution mode."""

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError(
            "run_id must be a non-empty string."
        )

    run_id = run_id.strip()

    if not re.fullmatch(
        r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}",
        run_id,
    ):
        raise ValueError(
            "Invalid run_id format."
        )

    if not isinstance(resume, bool):
        raise TypeError(
            "resume must be a boolean."
        )

    return run_id


def _validate_experiment_names(
    model_name,
    preprocessing_name,
):
    """Validate model and preprocessing identifiers."""

    if not isinstance(model_name, str):
        raise TypeError(
            "model_name must be a string."
        )

    if not isinstance(preprocessing_name, str):
        raise TypeError(
            "preprocessing_name must be a string."
        )

    model_name = model_name.strip().lower()
    preprocessing_name = preprocessing_name.strip().lower()

    if model_name not in config.MODEL_NAMES:
        raise ValueError(
            f"Unknown model: {model_name!r}"
        )

    if preprocessing_name not in config.PREPROCESSING_NAMES:
        raise ValueError(
            "Unknown preprocessing pipeline: "
            f"{preprocessing_name!r}"
        )

    return model_name, preprocessing_name


# =====================================================
# Dataset Manifest Fingerprints
# =====================================================

def _get_manifest_paths():
    """
    Return the finalized manifest paths used by dataset_builder.py.

    These are the same manifest filenames used by the
    current project dataset pipeline.
    """

    project_root = Path(__file__).resolve().parents[1]

    manifest_directory = (
        project_root
        / "results"
        / "dataset_analysis"
    )

    return {
        "train": (
            manifest_directory
            / "final_train_manifest.csv"
        ),
        "validation": (
            manifest_directory
            / "final_validation_manifest.csv"
        ),
        "test": (
            manifest_directory
            / "final_test_manifest.csv"
        ),
    }


def _get_manifest_fingerprints():
    """
    Calculate SHA-256 fingerprints of all three manifests.

    This detects changes to manifest contents between the
    original run and a later resume attempt.

    Note:
        This hashes the manifest files, not the image files
        referenced inside those manifests.
    """

    manifest_paths = _get_manifest_paths()
    fingerprints = {}

    for split_name, manifest_path in manifest_paths.items():

        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Required {split_name} manifest is missing: "
                f"{manifest_path}"
            )

        digest = hashlib.sha256()

        with manifest_path.open("rb") as file:

            for chunk in iter(
                lambda: file.read(1024 * 1024),
                b"",
            ):
                digest.update(chunk)

        fingerprints[split_name] = digest.hexdigest()

    return fingerprints


# =====================================================
# Metadata Management
# =====================================================

def _get_run_metadata_directory(
    model_name,
    preprocessing_name,
    run_id,
):
    """Return the metadata directory for one experiment run."""

    experiment_name = (
        f"{model_name}_{preprocessing_name}"
    )

    return (
        config.RESULTS_DIR
        / "experiment_metadata"
        / experiment_name
        / run_id
    )


def _get_run_configuration(
    model_name,
    preprocessing_name,
):
    """
    Build the configuration identity used to protect resume operations.

    Manifest fingerprints ensure that a resumed experiment
    uses the same train, validation and test split definitions.
    """

    return {
        "model": model_name,
        "preprocessing": preprocessing_name,
        "random_seed": int(config.RANDOM_SEED),
        "image_size": list(config.IMAGE_SIZE),
        "channels": int(config.CHANNELS),
        "batch_size": int(config.BATCH_SIZE),
        "epochs": int(config.EPOCHS),
        "learning_rate": float(config.LEARNING_RATE),
        "class_names": list(config.CLASS_NAMES),
        "num_classes": int(config.NUM_CLASSES),
        "dataset_root": str(config.DATASET_ROOT),
        "manifest_sha256": _get_manifest_fingerprints(),
    }


def _write_json_atomically(file_path, data):
    """Write JSON through a temporary file to avoid partial metadata."""

    file_path = Path(file_path)
    file_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = file_path.with_suffix(
        file_path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False,
            allow_nan=False,
        )

        file.flush()
        os.fsync(file.fileno())

    os.replace(
        temporary_path,
        file_path,
    )


def _read_json(file_path):
    """Read a JSON file and validate its top-level structure."""

    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(
            f"Required metadata file does not exist: {file_path}"
        )

    with file_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected a JSON object in {file_path}."
        )

    return data


def _prepare_run_metadata(
    model_name,
    preprocessing_name,
    run_id,
    resume,
):
    """
    Create or validate run metadata.

    Metadata is stored separately from callback-managed directories.
    """

    metadata_dir = _get_run_metadata_directory(
        model_name,
        preprocessing_name,
        run_id,
    )

    configuration_path = (
        metadata_dir / "configuration.json"
    )

    status_path = (
        metadata_dir / "status.json"
    )

    current_configuration = _get_run_configuration(
        model_name,
        preprocessing_name,
    )

    if resume:

        if not metadata_dir.is_dir():
            raise FileNotFoundError(
                "Cannot resume: run metadata directory does not exist."
            )

        saved_configuration = _read_json(
            configuration_path
        )

        saved_status = _read_json(
            status_path
        )

        if saved_configuration != current_configuration:
            raise ValueError(
                "Resume configuration mismatch. "
                "Model, preprocessing, seed, dataset path, "
                "manifest contents or training configuration "
                "differs from the original run."
            )

        if saved_status.get("status") == "completed":
            raise ValueError(
                "This run is already completed and cannot be resumed."
            )

        return metadata_dir, saved_status

    if metadata_dir.exists():
        raise FileExistsError(
            "Run metadata already exists. Use a new run ID "
            "or explicitly resume the existing run."
        )

    metadata_dir.mkdir(
        parents=True,
        exist_ok=False,
    )

    _write_json_atomically(
        configuration_path,
        current_configuration,
    )

    now = datetime.now(
        timezone.utc
    ).isoformat()

    initial_status = {
        "run_id": run_id,
        "model": model_name,
        "preprocessing": preprocessing_name,
        "status": "initialized",
        "current_stage": "initialization",
        "created_at": now,
        "updated_at": now,
        "completed_at": None,
        "error": None,
    }

    _write_json_atomically(
        status_path,
        initial_status,
    )

    return metadata_dir, initial_status


def _update_run_status(
    metadata_dir,
    status_data,
    **updates,
):
    """Update and persist the current run status."""

    status_data.update(updates)

    status_data["updated_at"] = (
        datetime.now(timezone.utc).isoformat()
    )

    _write_json_atomically(
        metadata_dir / "status.json",
        status_data,
    )


# =====================================================
# Metrics Persistence
# =====================================================

def _persist_final_metrics(
    model_name,
    preprocessing_name,
    run_id,
    metrics,
):
    """
    Persist the complete metrics dictionary atomically.

    This second write is required because evaluate_model()
    initially saves classification metrics before the
    experiment runner adds execution timing information.
    """

    metrics_path = (
        config.RESULTS_DIR
        / "experiments"
        / f"{model_name}_{preprocessing_name}"
        / run_id
        / "evaluation"
        / "metrics.json"
    )

    _write_json_atomically(
        metrics_path,
        metrics,
    )

    return metrics_path


def _validate_stored_training_time(value):
    """Validate a persisted training duration."""

    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError(
            "Stored training time must be a finite, "
            "non-negative number."
        )

    return float(value)


# =====================================================
# Checkpoint Management
# =====================================================

def _get_best_checkpoint_path(
    model_name,
    preprocessing_name,
    run_id,
):
    """Return the expected best-model checkpoint path."""

    experiment_name = (
        f"{model_name}_{preprocessing_name}"
    )

    return (
        config.RESULTS_DIR
        / "experiments"
        / experiment_name
        / run_id
        / "checkpoints"
        / "best_model.keras"
    )


def _load_best_checkpoint(checkpoint_path):
    """Load the best saved Keras model for final evaluation."""

    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            "Best-model checkpoint was not found. "
            f"Expected: {checkpoint_path}"
        )

    print(
        f"Loading best checkpoint: {checkpoint_path}"
    )

    # Compilation is unnecessary because this model is
    # used for inference and evaluation only.
    best_model = tf.keras.models.load_model(
        checkpoint_path,
        compile=False,
    )

    return best_model


# =====================================================
# Main Experiment Runner
# =====================================================

def run_experiment(
    model,
    preprocessing,
    model_name,
    preprocessing_name,
    run_id,
    resume=False,
):
    """
    Execute one complete model-preprocessing experiment.

    Steps:
        1. Validate run identity and execution mode.
        2. Prepare persistent run metadata.
        3. Determine the recovery stage.
        4. Load datasets.
        5. Train, resume training, or reconstruct history.
        6. Load the best saved checkpoint.
        7. Evaluate on the independent test dataset.
        8. Generate run-specific visualizations.
        9. Persist final metrics and completion status.

    Recovery behavior:
        initialization:
            Load datasets and start training fresh.

        dataset_loading:
            Retry dataset loading and start training fresh.

        training:
            Resume training using BackupAndRestore.

        checkpoint_loading:
            Skip training and load the best checkpoint.

        evaluation:
            Skip training and repeat evaluation.

        visualization:
            Skip training, repeat evaluation and regenerate
            visualizations.

    Returns:
        dict: Evaluation metrics and execution times.
    """

    run_id = _validate_run_settings(
        run_id,
        resume,
    )

    model_name, preprocessing_name = (
        _validate_experiment_names(
            model_name,
            preprocessing_name,
        )
    )

    experiment_start = time.perf_counter()

    print("\n" + "=" * 70)
    print("STARTING EXPERIMENT")
    print("=" * 70)

    print(f"Model          : {model_name}")
    print(f"Preprocessing  : {preprocessing_name}")
    print(f"Run ID         : {run_id}")
    print(
        f"Execution mode : {'RESUME' if resume else 'FRESH'}"
    )

    metadata_dir = None
    status_data = None

    try:

        # =================================================
        # 1. Prepare Metadata and Determine Recovery Stage
        # =================================================

        print("\n[1/5] Preparing run metadata...")

        metadata_dir, status_data = _prepare_run_metadata(
            model_name,
            preprocessing_name,
            run_id,
            resume,
        )

        saved_stage = status_data.get(
            "current_stage",
            "initialization",
        )

        valid_stages = {
            "initialization",
            "dataset_loading",
            "training",
            "checkpoint_loading",
            "evaluation",
            "visualization",
        }

        if resume and saved_stage not in valid_stages:
            raise ValueError(
                "Cannot resume from an unknown or terminal stage: "
                f"{saved_stage!r}"
            )

        # Determine whether training is required.
        training_required = (
            not resume
            or saved_stage in {
                "initialization",
                "dataset_loading",
                "training",
            }
        )

        # Only a run interrupted during training should use
        # the existing BackupAndRestore recovery mechanism.
        resume_training = (
            resume and saved_stage == "training"
        )

        # Preserve the post-training stage while loading data.
        if training_required:

            _update_run_status(
                metadata_dir,
                status_data,
                status="running",
                current_stage="dataset_loading",
                error=None,
            )

        else:

            _update_run_status(
                metadata_dir,
                status_data,
                status="running",
                error=None,
            )

        # =================================================
        # 2. Load Datasets
        # =================================================

        print("\n[2/5] Loading datasets...")

        dataset_start = time.perf_counter()

        train_ds, val_ds, test_ds, class_names = load_datasets(
            preprocessing_pipeline=preprocessing,
            model_name=model_name,
        )

        dataset_time = (
            time.perf_counter() - dataset_start
        )

        if not class_names:
            raise ValueError(
                "No class names were returned by dataset loader."
            )

        if list(class_names) != list(config.CLASS_NAMES):
            raise ValueError(
                "Dataset class order does not match config.CLASS_NAMES. "
                f"Expected {config.CLASS_NAMES}, "
                f"received {class_names}."
            )

        print(f"Classes: {class_names}")

        print(
            f"Dataset loading time: {dataset_time:.2f} seconds"
        )

        # =================================================
        # 3. Train, Resume, or Reconstruct Training History
        # =================================================

        if training_required:

            print("\n[3/5] Training model...")

            _update_run_status(
                metadata_dir,
                status_data,
                current_stage="training",
            )

            training_start = time.perf_counter()

            history = train_model(
                model=model,
                train_ds=train_ds,
                val_ds=val_ds,
                model_name=model_name,
                preprocessing_name=preprocessing_name,
                run_id=run_id,
                resume=resume_training,
            )

            training_time = (
                time.perf_counter() - training_start
            )

            if (
                not math.isfinite(training_time)
                or training_time < 0
            ):
                raise RuntimeError(
                    "Training returned an invalid duration."
                )

            print(
                f"Training time: {training_time:.2f} seconds"
            )

            # Training has successfully returned.
            # Persist its completion stage and duration.
            _update_run_status(
                metadata_dir,
                status_data,
                current_stage="checkpoint_loading",
                training_time_seconds=round(
                    training_time,
                    3,
                ),
            )

        else:

            print(
                "\n[3/5] Training already completed. "
                "Reconstructing history; skipping training..."
            )

            log_path = _get_training_log_path(
                model_name=model_name,
                preprocessing_name=preprocessing_name,
                run_id=run_id,
            )

            history = _load_complete_training_history(
                log_path
            )

            _validate_training_history(
                history,
                model_name,
            )

            training_time = _validate_stored_training_time(
                status_data.get(
                    "training_time_seconds",
                    0.0,
                )
            )

            print(
                f"Recovered completed epochs: {len(history.epoch)}"
            )

            print(
                "Recorded training time: "
                f"{training_time:.2f} seconds"
            )

            # Repeat post-training stages from checkpoint loading.
            _update_run_status(
                metadata_dir,
                status_data,
                current_stage="checkpoint_loading",
            )

        # =================================================
        # 4. Load Best Checkpoint and Evaluate
        # =================================================

        checkpoint_path = _get_best_checkpoint_path(
            model_name,
            preprocessing_name,
            run_id,
        )

        print("\nLoading best checkpoint...")

        best_model = _load_best_checkpoint(
            checkpoint_path
        )

        print(
            "\n[4/5] Evaluating best checkpoint "
            "on test dataset..."
        )

        _update_run_status(
            metadata_dir,
            status_data,
            current_stage="evaluation",
        )

        evaluation_start = time.perf_counter()

        metrics, cm = evaluate_model(
            model=best_model,
            test_ds=test_ds,
            class_names=class_names,
            model_name=model_name,
            preprocessing_name=preprocessing_name,
            run_id=run_id,
        )

        evaluation_time = (
            time.perf_counter() - evaluation_start
        )

        if not isinstance(metrics, dict):
            raise TypeError(
                "evaluate_model() must return metrics as a dictionary."
            )

        if cm is None:
            raise ValueError(
                "evaluate_model() did not return a confusion matrix."
            )

        if (
            not math.isfinite(evaluation_time)
            or evaluation_time < 0
        ):
            raise RuntimeError(
                "Invalid evaluation duration."
            )

        print(
            f"Evaluation time: {evaluation_time:.2f} seconds"
        )

        # =================================================
        # 5. Generate Visualizations
        # =================================================

        _update_run_status(
            metadata_dir,
            status_data,
            current_stage="visualization",
        )

        print("\n[5/5] Generating visualizations...")

        visualization_start = time.perf_counter()

        plot_training_history(
            history=history,
            model_name=model_name,
            preprocessing_name=preprocessing_name,
            run_id=run_id,
        )

        plot_confusion_matrix(
            cm=cm,
            class_names=class_names,
            model_name=model_name,
            preprocessing_name=preprocessing_name,
            run_id=run_id,
        )

        visualization_time = (
            time.perf_counter() - visualization_start
        )

        if (
            not math.isfinite(visualization_time)
            or visualization_time < 0
        ):
            raise RuntimeError(
                "Invalid visualization duration."
            )

        print(
            f"Visualization time: {visualization_time:.2f} seconds"
        )

        # =================================================
        # 6. Record Execution Metrics
        # =================================================

        total_time = (
            time.perf_counter() - experiment_start
        )

        if not math.isfinite(total_time) or total_time < 0:
            raise RuntimeError(
                "Invalid total experiment duration."
            )

        metrics["run_id"] = run_id
        metrics["model"] = model_name
        metrics["preprocessing"] = preprocessing_name
        metrics["random_seed"] = int(config.RANDOM_SEED)

        metrics["dataset_loading_time_seconds"] = round(
            dataset_time,
            3,
        )

        metrics["training_time_seconds"] = round(
            training_time,
            3,
        )

        metrics["evaluation_time_seconds"] = round(
            evaluation_time,
            3,
        )

        metrics["visualization_time_seconds"] = round(
            visualization_time,
            3,
        )

        metrics["total_experiment_time_seconds"] = round(
            total_time,
            3,
        )

        metrics["checkpoint_path"] = str(
            checkpoint_path
        )

        # Persist complete metrics, including timing fields.
        metrics_path = _persist_final_metrics(
            model_name=model_name,
            preprocessing_name=preprocessing_name,
            run_id=run_id,
            metrics=metrics,
        )

        # =================================================
        # 7. Persist Final Status
        # =================================================

        _update_run_status(
            metadata_dir,
            status_data,
            status="completed",
            current_stage="completed",
            completed_at=datetime.now(
                timezone.utc
            ).isoformat(),
            error=None,
            dataset_loading_time_seconds=round(
                dataset_time,
                3,
            ),
            training_time_seconds=round(
                training_time,
                3,
            ),
            evaluation_time_seconds=round(
                evaluation_time,
                3,
            ),
            visualization_time_seconds=round(
                visualization_time,
                3,
            ),
            total_experiment_time_seconds=round(
                total_time,
                3,
            ),
            metrics_path=str(metrics_path),
        )

        print("\n" + "=" * 70)
        print("EXPERIMENT COMPLETED")
        print("=" * 70)

        print(f"Model         : {model_name}")
        print(f"Preprocessing : {preprocessing_name}")
        print(f"Run ID        : {run_id}")
        print(f"Total time    : {total_time:.2f} seconds")
        print(f"Checkpoint    : {checkpoint_path}")
        print(f"Metrics       : {metrics_path}")
        print(f"Metadata      : {metadata_dir}")

        return metrics

    except Exception as error:

        if metadata_dir is not None and status_data is not None:

            try:

                _update_run_status(
                    metadata_dir,
                    status_data,
                    status="failed",
                    current_stage=status_data.get(
                        "current_stage",
                        "unknown",
                    ),
                    error={
                        "type": type(error).__name__,
                        "message": str(error),
                    },
                )

            except Exception as metadata_error:

                print(
                    "WARNING: Could not persist failure status: "
                    f"{metadata_error}"
                )

        print("\n" + "=" * 70)
        print("EXPERIMENT FAILED")
        print("=" * 70)

        print(f"Run ID: {run_id}")

        print(
            f"Error: {type(error).__name__}: {error}"
        )

        raise
