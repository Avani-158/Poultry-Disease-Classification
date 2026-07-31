"""
=========================================================
Main File
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models
=========================================================
"""

import tensorflow as tf
from tensorflow.keras import mixed_precision

mixed_precision.set_global_policy("mixed_float16")

from utils.model_registry import get_model
from preprocessing import get_pipeline
from utils.experiment import run_experiment

# =====================================================
# Experiment Configuration
# =====================================================

MODEL_NAME = "cnn"
PREPROCESSING = "basic"
NUM_CLASSES = 4

# =====================================================
# Build Model
# =====================================================

print(f"\nLoading Model : {MODEL_NAME.upper()}")

model = get_model(
    MODEL_NAME,
    NUM_CLASSES
)

# =====================================================
# Load Preprocessing Pipeline
# =====================================================

print(f"Using Preprocessing : {PREPROCESSING.capitalize()}")

pipeline = get_pipeline(
    PREPROCESSING
)

# =====================================================
# Run Experiment
# =====================================================

print("\nStarting Training...\n")

results = run_experiment(
    model=model,
    preprocessing=pipeline,
    model_name=MODEL_NAME,
    preprocessing_name=PREPROCESSING
)

# =====================================================
# Final Results
# =====================================================

print("\n=======================================")
print("EXPERIMENT COMPLETED SUCCESSFULLY")
print("=======================================\n")

print("Final Metrics")

for metric, value in results.items():
    print(f"{metric:<12}: {value:.4f}")