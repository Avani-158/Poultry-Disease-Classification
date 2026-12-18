
"""
=========================================================
Training Callbacks
=========================================================

Provides:
1. Run-specific best-model checkpointing.
2. Training recovery after interruption.
3. Persistent callback state across interruptions.
4. Early stopping.
5. Adaptive learning-rate reduction.
6. Run-specific CSV training logs.

Each experiment run receives an isolated directory.
"""

import json
import math
import os
import re

import tensorflow as tf

import config


# =====================================================
# Run Directory Validation
# =====================================================

def _validate_run_id(run_id):
    """Validate run ID before using it in filesystem paths."""

    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("run_id must be a non-empty string.")

    run_id = run_id.strip()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError(f"Invalid run ID: {run_id!r}")

    return run_id


# =====================================================
# Experiment Name Validation
# =====================================================

def _validate_experiment_names(model_name, preprocessing_name):
    """Validate and normalize experiment identifiers."""

    if not isinstance(model_name, str):
        raise TypeError("model_name must be a string.")

    if not isinstance(preprocessing_name, str):
        raise TypeError("preprocessing_name must be a string.")

    model_name = model_name.strip().lower()
    preprocessing_name = preprocessing_name.strip().lower()

    if model_name not in config.MODEL_NAMES:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available models: {config.MODEL_NAMES}"
        )

    if preprocessing_name not in config.PREPROCESSING_NAMES:
        raise ValueError(
            f"Unknown preprocessing pipeline '{preprocessing_name}'. "
            f"Available pipelines: {config.PREPROCESSING_NAMES}"
        )

    return model_name, preprocessing_name


# =====================================================
# Callback State Persistence
# =====================================================

def _read_callback_state(state_path):
    """Read and validate previously saved callback state."""

    if not state_path.is_file():
        return None

    with state_path.open("r", encoding="utf-8") as file:
        state = json.load(file)

    if not isinstance(state, dict):
        raise ValueError("Callback state must contain a JSON object.")

    required_keys = {
        "version",
        "best_metric",
        "early_stopping_wait",
        "reduce_lr_wait",
        "reduce_lr_cooldown_counter",
    }

    missing = required_keys.difference(state)

    if missing:
        raise ValueError(
            f"Callback state is missing fields: {sorted(missing)}"
        )

    if state["version"] != 1:
        raise ValueError(
            f"Unsupported callback state version: {state['version']}"
        )

    best_metric = state["best_metric"]

    if best_metric is not None:
        if (
            isinstance(best_metric, bool)
            or not isinstance(best_metric, (int, float))
            or not math.isfinite(best_metric)
        ):
            raise ValueError("Invalid best_metric in callback state.")

    for key in (
        "early_stopping_wait",
        "reduce_lr_wait",
        "reduce_lr_cooldown_counter",
    ):
        value = state[key]

        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"Invalid callback state value: {key}")

    return state


def _write_callback_state(state_path, state):
    """Atomically persist callback state as JSON."""

    state_path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = state_path.with_suffix(".json.tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(
            state,
            file,
            indent=4,
            allow_nan=False,
        )
        file.flush()
        os.fsync(file.fileno())

    os.replace(temporary_path, state_path)


class CallbackStatePersistence(tf.keras.callbacks.Callback):
    """
    Persist state for callbacks whose internal state is not
    guaranteed to be restored by BackupAndRestore.

    This callback must be placed after ModelCheckpoint,
    EarlyStopping, ReduceLROnPlateau and CSVLogger.
    """

    def __init__(
        self,
        state_path,
        early_stopping,
        reduce_lr,
        initial_state=None,
    ):
        super().__init__()

        self.state_path = state_path
        self.early_stopping = early_stopping
        self.reduce_lr = reduce_lr
        self.initial_state = initial_state

    def on_train_begin(self, logs=None):
        """Restore callback state after model recovery."""

        if self.initial_state is None:
            return

        state = self.initial_state

        if state["best_metric"] is not None:
            self.early_stopping.best = state["best_metric"]
            self.reduce_lr.best = state["best_metric"]

        self.early_stopping.wait = state["early_stopping_wait"]

        self.reduce_lr.wait = state["reduce_lr_wait"]

        self.reduce_lr.cooldown_counter = (
            state["reduce_lr_cooldown_counter"]
        )

        print("\nRestored callback state:")
        print(f"Early stopping wait: {self.early_stopping.wait}")
        print(f"Reduce LR wait     : {self.reduce_lr.wait}")
        print(
            "Reduce LR cooldown : "
            f"{self.reduce_lr.cooldown_counter}"
        )

    def on_epoch_end(self, epoch, logs=None):
        """Save callback state after the other callbacks update."""

        checkpoint_callback = self.early_stopping

        best_metric = checkpoint_callback.best

        if best_metric is None or not math.isfinite(float(best_metric)):
            best_metric = None
        else:
            best_metric = float(best_metric)

        state = {
            "version": 1,
            "last_completed_epoch": int(epoch) + 1,
            "best_metric": best_metric,
            "early_stopping_wait": int(
                self.early_stopping.wait
            ),
            "reduce_lr_wait": int(
                self.reduce_lr.wait
            ),
            "reduce_lr_cooldown_counter": int(
                self.reduce_lr.cooldown_counter
            ),
        }

        _write_callback_state(self.state_path, state)


# =====================================================
# Callback Factory
# =====================================================

def get_callbacks(
    model_name: str,
    preprocessing_name: str,
    run_id: str,
    resume: bool = False,
):
    """
    Create callbacks for one isolated experiment run.

    Args:
        model_name:
            Registered model architecture.

        preprocessing_name:
            Registered preprocessing pipeline.

        run_id:
            Unique experiment run identifier.

        resume:
            Whether this is an explicitly requested recovery run.

    Returns:
        List of Keras callbacks.
    """

    # -------------------------------------------------
    # Validate inputs
    # -------------------------------------------------

    model_name, preprocessing_name = _validate_experiment_names(
        model_name,
        preprocessing_name,
    )

    run_id = _validate_run_id(run_id)

    if not isinstance(resume, bool):
        raise TypeError("resume must be a boolean.")

    if config.MONITOR_METRIC != "val_loss":
        raise ValueError(
            "This callback implementation currently expects "
            "MONITOR_METRIC='val_loss'."
        )

    if config.MONITOR_MODE != "min":
        raise ValueError(
            "This callback implementation currently expects "
            "MONITOR_MODE='min'."
        )

    # -------------------------------------------------
    # Construct run-specific directories
    # -------------------------------------------------

    experiment_name = f"{model_name}_{preprocessing_name}"

    run_dir = (
        config.RESULTS_DIR
        / "experiments"
        / experiment_name
        / run_id
    )

    log_dir = run_dir / "logs"
    checkpoint_dir = run_dir / "checkpoints"

    backup_dir = checkpoint_dir / "training_backup"

    best_model_path = checkpoint_dir / "best_model.keras"

    training_log_path = log_dir / "training_log.csv"

    state_path = checkpoint_dir / "callback_state.json"

    # -------------------------------------------------
    # Protect existing runs
    # -------------------------------------------------

    if resume:
        if not run_dir.is_dir():
            raise FileNotFoundError(
                f"Cannot resume run '{run_id}'. "
                f"Run directory does not exist: {run_dir}"
            )

        if not log_dir.is_dir() or not checkpoint_dir.is_dir():
            raise FileNotFoundError(
                "Cannot resume: required log or checkpoint "
                "directory is missing."
            )

        if not backup_dir.is_dir() or not any(backup_dir.iterdir()):
            raise RuntimeError(
                f"Cannot resume run '{run_id}'. "
                "Training recovery backup is missing or empty."
            )

        if not training_log_path.is_file():
            raise FileNotFoundError(
                "Cannot resume: training CSV log is missing."
            )

        callback_state = _read_callback_state(state_path)

        if callback_state is None:
            raise FileNotFoundError(
                "Cannot resume safely: callback_state.json is missing."
            )

    else:
        if run_dir.exists():
            raise FileExistsError(
                f"Run directory already exists: {run_dir}. "
                "Use a new run ID for a fresh experiment or "
                "explicitly resume the existing run."
            )

        # Create directories only after all validation passes.
        log_dir.mkdir(parents=True, exist_ok=False)
        checkpoint_dir.mkdir(parents=True, exist_ok=False)

        callback_state = None

    # -------------------------------------------------
    # Restore previous best metric for ModelCheckpoint
    # -------------------------------------------------

    initial_best_metric = None

    if callback_state is not None:
        initial_best_metric = callback_state["best_metric"]

    # -------------------------------------------------
    # Create individual callbacks
    # -------------------------------------------------

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=config.EARLY_STOPPING_PATIENCE,
        mode="min",
        restore_best_weights=False,
        verbose=1,
    )

    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.2,
        patience=config.REDUCE_LR_PATIENCE,
        min_lr=1e-6,
        mode="min",
        verbose=1,
    )

    # -------------------------------------------------
    # Callback list
    # -------------------------------------------------

    callbacks = [

        # 1. Recover model and optimizer state.
        tf.keras.callbacks.BackupAndRestore(
            backup_dir=str(backup_dir),
            save_freq="epoch",
            delete_checkpoint=False,
        ),

        # 2. Preserve the best validation checkpoint.
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(best_model_path),
            monitor=config.MONITOR_METRIC,
            save_best_only=config.SAVE_BEST_ONLY,
            mode=config.MONITOR_MODE,
            save_weights_only=False,
            initial_value_threshold=initial_best_metric,
            verbose=1,
        ),

        # 3. Early stopping.
        early_stopping,

        # 4. Adaptive learning-rate reduction.
        reduce_lr,

        # 5. Append training history.
        tf.keras.callbacks.CSVLogger(
            filename=str(training_log_path),
            separator=",",
            append=resume,
        ),

        # 6. Persist callback state after all other callbacks.
        CallbackStatePersistence(
            state_path=state_path,
            early_stopping=early_stopping,
            reduce_lr=reduce_lr,
            initial_state=callback_state,
        ),
    ]

    # -------------------------------------------------
    # Initial state for a fresh run
    # -------------------------------------------------

    if not resume:
        _write_callback_state(
            state_path,
            {
                "version": 1,
                "last_completed_epoch": 0,
                "best_metric": None,
                "early_stopping_wait": 0,
                "reduce_lr_wait": 0,
                "reduce_lr_cooldown_counter": 0,
            },
        )

    print("\nRun-specific callback configuration")
    print(f"Run directory : {run_dir}")
    print(f"Best model    : {best_model_path}")
    print(f"Recovery      : {backup_dir}")
    print(f"Callback state: {state_path}")
    print(f"Training log  : {training_log_path}")
    print(f"Resume mode   : {resume}")

    if initial_best_metric is not None:
        print(f"Previous best : {initial_best_metric:.6f}")

    return callbacks
