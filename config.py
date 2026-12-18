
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

DATASET_ROOT = (
    PROJECT_ROOT / "dataset" / "original" / "data" / "data"
)

TRAIN_DIR = DATASET_ROOT / "train"
VAL_DIR = DATASET_ROOT / "val"
TEST_DIR = DATASET_ROOT / "test"

RESULTS_DIR = PROJECT_ROOT / "results"

DATASET_ANALYSIS_DIR = RESULTS_DIR / "dataset_analysis"
EXPERIMENTS_DIR = RESULTS_DIR / "experiments"
FIGURES_DIR = RESULTS_DIR / "figures"
REPORTS_DIR = RESULTS_DIR / "reports"
LOGS_DIR = RESULTS_DIR / "logs"

SAVED_MODELS_DIR = PROJECT_ROOT / "saved_models"
CHECKPOINTS_DIR = SAVED_MODELS_DIR / "checkpoints"


# =====================================================
# Create Required Directories
# =====================================================

REQUIRED_DIRECTORIES = [
    RESULTS_DIR,
    DATASET_ANALYSIS_DIR,
    EXPERIMENTS_DIR,
    FIGURES_DIR,
    REPORTS_DIR,
    LOGS_DIR,
    SAVED_MODELS_DIR,
    CHECKPOINTS_DIR,
]

for directory in REQUIRED_DIRECTORIES:
    directory.mkdir(parents=True, exist_ok=True)


# =====================================================
# Dataset Information
# =====================================================

CLASS_NAMES = [
    "Coccidiosis",
    "Healthy",
    "New Castle Disease",
    "Salmonella",
]

NUM_CLASSES = len(CLASS_NAMES)

IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
)

# Maximum images sampled per class during dataset analysis.
MAX_IMAGES_PER_CLASS = 5000


# =====================================================
# Image Parameters
# =====================================================

IMAGE_SIZE = (224, 224)
CHANNELS = 3


# =====================================================
# Models and Preprocessing Pipelines
# =====================================================

MODEL_NAMES = [
    "cnn",
    "lenet",
    "alexnet",
    "googlenet",
    "vgg16",
    "inceptionv3",
    "resnet50",
    "densenet121",
    "mobilenetv2",
    "efficientnetb0",
]

PREPROCESSING_NAMES = [
    "basic",
    "enhanced",
    "advanced",
]

TOTAL_EXPERIMENTS = (
    len(MODEL_NAMES) * len(PREPROCESSING_NAMES)
)


# =====================================================
# Training Parameters
# =====================================================

BATCH_SIZE = 8

# Maximum epochs. Early stopping may terminate training sooner.
EPOCHS = 30

LEARNING_RATE = 0.001

RANDOM_SEED = 42


# =====================================================
# GPU and Precision Settings
# =====================================================

GPU_MEMORY_GROWTH = True

USE_MIXED_PRECISION = True
MIXED_PRECISION_POLICY = "mixed_float16"


# =====================================================
# Reproducibility Settings
# =====================================================

DETERMINISTIC_OPERATIONS = True


# =====================================================
# Evaluation Settings
# =====================================================

CLASSIFICATION_AVERAGES = [
    "macro",
    "weighted",
]


# =====================================================
# Experiment Settings
# =====================================================

SAVE_BEST_ONLY = True

MONITOR_METRIC = "val_loss"
MONITOR_MODE = "min"

EARLY_STOPPING_PATIENCE = 7
REDUCE_LR_PATIENCE = 3


# =====================================================
# File Formats
# =====================================================

METRICS_FORMAT = "json"
TABULAR_RESULTS_FORMAT = "csv"
FIGURE_FORMAT = "png"
MODEL_FORMAT = "keras"
