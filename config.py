"""
=========================================================
Configuration File
Project : Comparative Analysis of Deep Learning Models
Dataset : Poultry Disease Classification
=========================================================
"""

from pathlib import Path

# =====================================================
# Project Paths
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent

# Dataset
DATASET_ROOT = PROJECT_ROOT / "dataset" / "original" / "data" / "data"

TRAIN_DIR = DATASET_ROOT / "train"
VAL_DIR = DATASET_ROOT / "val"
TEST_DIR = DATASET_ROOT / "test"

# Results
RESULTS_DIR = PROJECT_ROOT / "results"
DATASET_ANALYSIS_DIR = RESULTS_DIR / "dataset_analysis"

# Saved Models
SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"

# =====================================================
# Create Required Directories
# =====================================================

directories = [
    RESULTS_DIR,
    DATASET_ANALYSIS_DIR,
    SAVED_MODELS_DIR
]

for directory in directories:
    directory.mkdir(parents=True, exist_ok=True)

# =====================================================
# Dataset Information
# =====================================================

CLASS_NAMES = [
    "Coccidiosis",
    "Healthy",
    "New Castle Disease",
    "Salmonella"
]

IMAGE_EXTENSIONS = [
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp"
]

# =====================================================
# Image Parameters
# =====================================================

IMAGE_SIZE = (224, 224)

CHANNELS = 3

MAX_IMAGES_PER_CLASS = 5000

# =====================================================
# Training Dataset Size (For Experiments)
# =====================================================

TRAIN_IMAGES = 50000
VAL_IMAGES = 10000
TEST_IMAGES = 15000

# =====================================================
# Training Parameters
# =====================================================

BATCH_SIZE = 32

EPOCHS = 30

LEARNING_RATE = 0.001

RANDOM_SEED = 42