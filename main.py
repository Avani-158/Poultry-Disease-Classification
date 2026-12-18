
"""
=========================================================
Main Experiment Runner
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models
Dataset : Poultry Disease Classification
=========================================================

Usage:
    python main.py
        Run all configured experiments with fresh run IDs.

    python main.py --model cnn --preprocessing basic
        Run one fresh experiment.

    python main.py --model resnet50
        Run one model with all preprocessing pipelines.

    python main.py --preprocessing advanced
        Run all models with advanced preprocessing.

    python main.py --model cnn --preprocessing basic --resume RUN_ID
        Resume one explicitly selected interrupted experiment.
"""

import argparse
import gc
import re
import sys
import uuid

from datetime import datetime

import tensorflow as tf

import config


# =====================================================
# Run ID Management
# =====================================================

def generate_run_id():
    """Generate a unique ID for a fresh experiment."""

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    unique_suffix = uuid.uuid4().hex[:8]

    return f"run_{timestamp}_{unique_suffix}"


def validate_run_id(run_id):
    """
    Validate an explicitly supplied run ID.

    Restrict characters to prevent unsafe directory paths.
    """

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("Run ID must be a non-empty string.")

    run_id = run_id.strip()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError(
            "Invalid run ID. Use only letters, numbers, "
            "underscores and hyphens."
        )

    return run_id


# =====================================================
# Reproducibility and GPU Configuration
# =====================================================

def configure_tensorflow():
    """Configure GPU memory growth, determinism and precision."""

    # Enable deterministic operations before GPU initialization.
    if config.DETERMINISTIC_OPERATIONS:
        try:
            tf.config.experimental.enable_op_determinism()
            print("Deterministic operations: Enabled")
        except (AttributeError, RuntimeError) as error:
            print(
                "Warning: Could not enable deterministic "
                f"operations: {error}"
            )

    # Configure GPU memory growth.
    if config.GPU_MEMORY_GROWTH:
        gpus = tf.config.list_physical_devices("GPU")

        if gpus:
            for gpu in gpus:
                try:
                    tf.config.experimental.set_memory_growth(
                        gpu, True
                    )
                except RuntimeError as error:
                    print(
                        "Warning: GPU memory growth could not "
                        f"be set: {error}"
                    )

            print(f"GPUs detected: {len(gpus)}")
        else:
            print(
                "No GPU detected. TensorFlow will use "
                "available devices."
            )

    # Configure mixed precision.
    if config.USE_MIXED_PRECISION:
        tf.keras.mixed_precision.set_global_policy(
            config.MIXED_PRECISION_POLICY
        )
    else:
        tf.keras.mixed_precision.set_global_policy("float32")

    print(
        "Mixed precision policy:",
        tf.keras.mixed_precision.global_policy()
    )


def set_experiment_seed():
    """
    Reset random seeds before each experiment.

    Each fresh experiment starts with the same configured
    base seed. A resumed experiment must use the same seed.
    """

    tf.keras.utils.set_random_seed(config.RANDOM_SEED)

    print(f"Experiment random seed: {config.RANDOM_SEED}")


# =====================================================
# Command-Line Arguments
# =====================================================

def parse_arguments():
    """Read model, preprocessing and recovery options."""

    parser = argparse.ArgumentParser(
        description="Poultry Disease Classification Experiments"
    )

    parser.add_argument(
        "--model",
        type=str.lower,
        choices=config.MODEL_NAMES,
        default=None,
        help="Model architecture to run."
    )

    parser.add_argument(
        "--preprocessing",
        type=str.lower,
        choices=config.PREPROCESSING_NAMES,
        default=None,
        help="Preprocessing pipeline to use."
    )

    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        metavar="RUN_ID",
        help=(
            "Resume a specific interrupted experiment. "
            "Requires both --model and --preprocessing."
        )
    )

    args = parser.parse_args()

    # Resume is supported for exactly one experiment.
    if args.resume is not None:
        if args.model is None or args.preprocessing is None:
            parser.error(
                "--resume requires both --model and --preprocessing."
            )

        try:
            args.resume = validate_run_id(args.resume)
        except ValueError as error:
            parser.error(str(error))

    return args


# =====================================================
# Result Display
# =====================================================

def display_results(results):
    """Print experiment metrics safely."""

    if not results:
        print("No metrics were returned.")
        return

    for metric, value in results.items():

        if isinstance(value, (int, float)) and not isinstance(value, bool):
            print(f"{metric:<35}: {value:.4f}")
        else:
            print(f"{metric:<35}: {value}")


# =====================================================
# Run a Single Experiment
# =====================================================

def run_single_experiment(
    model_name,
    preprocessing_name,
    run_id,
    resume=False,
):
    """Build a model and execute one identified experiment."""

    from utils.model_registry import get_model
    from preprocessing import get_pipeline
    from utils.experiment import run_experiment

    print("\n" + "=" * 70)
    print(f"MODEL          : {model_name.upper()}")
    print(f"PREPROCESSING  : {preprocessing_name.upper()}")
    print(f"RUN ID         : {run_id}")
    print(f"RUN MODE       : {'RESUME' if resume else 'FRESH'}")
    print("=" * 70)

    # Reset seed before model initialization.
    set_experiment_seed()

    # Build model.
    model = get_model(
        model_name,
        config.NUM_CLASSES
    )

    # Load preprocessing pipeline.
    pipeline = get_pipeline(preprocessing_name)

    # Execute experiment.
    results = run_experiment(
        model=model,
        preprocessing=pipeline,
        model_name=model_name,
        preprocessing_name=preprocessing_name,
        run_id=run_id,
        resume=resume,
    )

    print("\nExperiment Results")
    display_results(results)

    return results


# =====================================================
# Main Experiment Runner
# =====================================================

def main():

    args = parse_arguments()

    configure_tensorflow()

    # Select models.
    models = (
        [args.model]
        if args.model
        else config.MODEL_NAMES
    )

    # Select preprocessing pipelines.
    preprocessing_pipelines = (
        [args.preprocessing]
        if args.preprocessing
        else config.PREPROCESSING_NAMES
    )

    total_experiments = (
        len(models) * len(preprocessing_pipelines)
    )

    print("\n" + "=" * 70)
    print("POULTRY DISEASE CLASSIFICATION")
    print("COMPARATIVE DEEP LEARNING EXPERIMENTS")
    print("=" * 70)

    print(f"Models selected          : {len(models)}")
    print(f"Preprocessing pipelines  : {len(preprocessing_pipelines)}")
    print(f"Experiments planned      : {total_experiments}")
    print(f"Number of classes        : {config.NUM_CLASSES}")
    print(f"Image size               : {config.IMAGE_SIZE}")
    print(f"Batch size               : {config.BATCH_SIZE}")
    print(f"Epochs                   : {config.EPOCHS}")
    print(f"Base random seed         : {config.RANDOM_SEED}")

    successful_experiments = []
    failed_experiments = []

    experiment_number = 0

    # -------------------------------------------------
    # Sequential experiment execution
    # -------------------------------------------------

    for model_name in models:

        for preprocessing_name in preprocessing_pipelines:

            experiment_number += 1

            print(
                f"\nExperiment {experiment_number}/{total_experiments}"
            )

            # An explicitly resumed run uses its supplied ID.
            # Every fresh experiment gets a new unique ID.
            if args.resume is not None:
                run_id = args.resume
                resume = True
            else:
                run_id = generate_run_id()
                resume = False

            try:
                results = run_single_experiment(
                    model_name=model_name,
                    preprocessing_name=preprocessing_name,
                    run_id=run_id,
                    resume=resume,
                )

                successful_experiments.append({
                    "model": model_name,
                    "preprocessing": preprocessing_name,
                    "run_id": run_id,
                    "metrics": results,
                })

            except Exception as error:

                print("\nEXPERIMENT FAILED")
                print(f"Model         : {model_name}")
                print(f"Preprocessing : {preprocessing_name}")
                print(f"Run ID        : {run_id}")
                print(f"Error         : {error}")

                failed_experiments.append({
                    "model": model_name,
                    "preprocessing": preprocessing_name,
                    "run_id": run_id,
                    "error": str(error),
                })

            finally:
                # Release TensorFlow resources before the next run.
                tf.keras.backend.clear_session()
                gc.collect()

    # =================================================
    # Final Summary
    # =================================================

    print("\n" + "=" * 70)
    print("EXPERIMENT SUMMARY")
    print("=" * 70)

    print(f"Total experiments      : {total_experiments}")
    print(f"Successful experiments : {len(successful_experiments)}")
    print(f"Failed experiments     : {len(failed_experiments)}")

    if successful_experiments:
        print("\nSuccessful experiments:")

        for experiment in successful_experiments:
            print(
                f"- {experiment['model']} + "
                f"{experiment['preprocessing']} "
                f"[{experiment['run_id']}]"
            )

    if failed_experiments:
        print("\nFailed experiments:")

        for experiment in failed_experiments:
            print(
                f"- {experiment['model']} + "
                f"{experiment['preprocessing']} "
                f"[{experiment['run_id']}]: "
                f"{experiment['error']}"
            )

    if len(successful_experiments) == total_experiments:
        print("\nAll experiments completed successfully!")
    else:
        print("\nSome experiments need attention.")

    return 1 if failed_experiments else 0


# =====================================================
# Entry Point
# =====================================================

if __name__ == "__main__":
    sys.exit(main())
