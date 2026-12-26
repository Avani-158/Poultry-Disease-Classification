
# Poultry Disease Classification
### A Comparative Study of Deep Learning Architectures and Image Preprocessing Techniques

A research-oriented deep learning project for classifying poultry diseases from images. This project evaluates **10 deep learning architectures** across **3 image preprocessing pipelines**, resulting in 30 experimental configurations.

The study focuses on classification performance, class-wise metrics, training cost, inference efficiency, and the effect of preprocessing on model performance.

---

## Table of Contents

- [Overview](#overview)
- [Research Objectives](#research-objectives)
- [Dataset](#dataset)
- [Dataset Preparation and Leakage Control](#dataset-preparation-and-leakage-control)
- [Deep Learning Architectures](#deep-learning-architectures)
- [Preprocessing Pipelines](#preprocessing-pipelines)
- [Experimental Configuration](#experimental-configuration)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [GPU Configuration](#gpu-configuration)
- [Running Experiments](#running-experiments)
- [Experiment Recovery](#experiment-recovery)
- [Evaluation Metrics](#evaluation-metrics)
- [Experimental Results](#experimental-results)
- [Visual Analysis](#visual-analysis)
- [Reproducibility](#reproducibility)
- [Limitations](#limitations)
- [Future Work](#future-work)

---

## Overview

Poultry diseases can adversely affect animal health, farm productivity, and the poultry industry. Image-based deep learning provides a potential approach for automated disease classification.

This project implements a comparative experimental framework to investigate how different neural network architectures and image preprocessing strategies affect poultry disease classification.

The framework evaluates:

- 10 deep learning architectures.
- 3 preprocessing pipelines.
- 30 model-preprocessing combinations.
- Four poultry disease categories.
- Classification performance and inference efficiency.
- Training history, confusion matrices, and class-wise performance.

The experiments use a consistent dataset split, image resolution, training configuration, and evaluation procedure to support a controlled comparison.

## Research Objectives

1. Compare the classification performance of different CNN-based architectures.
2. Evaluate the impact of basic, enhanced, and advanced image preprocessing.
3. Investigate the relationship between model complexity and classification performance.
4. Compare macro-averaged and weighted classification metrics.
5. Measure training duration, inference latency, and throughput.
6. Identify configurations that offer a practical balance between accuracy and computational efficiency.

---

## Dataset

**Dataset:** [Poultry Diseases Dataset – Kaggle](https://www.kaggle.com/datasets/chandrashekarnatesh/poultry-diseases)

The project considers four classes:

| Class | Description |
|---|---|
| Coccidiosis | Poultry disease caused by coccidian parasites |
| Healthy | Healthy poultry samples |
| New Castle Disease | Newcastle disease |
| Salmonella | Salmonella infection |

### Final experimental dataset

The final component-level split contains 8,029 images.

| Split | Images |
|---|---:|
| Training | 5,614 |
| Validation | 1,213 |
| Testing | 1,202 |
| **Total** | **8,029** |

The final split is generated using a fixed random seed of 42.

The test set contains:

| Class | Test samples |
|---|---:|
| Coccidiosis | 361 |
| Healthy | 360 |
| New Castle Disease | 84 |
| Salmonella | 397 |

The test distribution is imbalanced, particularly for New Castle Disease. Macro-averaged metrics and class-wise recall are therefore important when interpreting the results.

---

## Dataset Preparation and Leakage Control

An important part of this project is dataset auditing and split validation.

The original dataset contains augmented and related image variants. Randomly distributing such images across training, validation, and testing can cause data leakage and overly optimistic evaluation results.

The project therefore includes dataset analysis and component-level split preparation.

The preparation workflow includes:

1. Dataset inventory and image integrity analysis.
2. Image format and resolution analysis.
3. Exact duplicate detection.
4. Cross-class duplicate and label-conflict analysis.
5. Source-family and connected-component grouping.
6. Component-level stratified splitting.
7. Final train, validation, and test manifest generation.
8. Validation of split assignments and overlap.

The final manifests are:

- `final_train_manifest.csv`
- `final_validation_manifest.csv`
- `final_test_manifest.csv`

The dataset builder uses these manifests instead of independently rediscovering the splits from directory names.

**Leakage-control note:** Exact duplicate overlap was checked in the final splits. This should not be interpreted as proof that all perceptual or near-duplicate leakage has been eliminated.

---

## Deep Learning Architectures

The framework evaluates the following ten architectures.

| Architecture | Category |
|---|---|
| CNN | Custom CNN |
| LeNet | Classical CNN |
| AlexNet | Classical CNN |
| GoogLeNet | GoogLeNet-inspired CNN |
| VGG16 | Transfer learning |
| InceptionV3 | Transfer learning |
| ResNet50 | Transfer learning |
| DenseNet121 | Transfer learning |
| MobileNetV2 | Transfer learning |
| EfficientNetB0 | Transfer learning |

The VGG16, InceptionV3, ResNet50, DenseNet121, MobileNetV2, and EfficientNetB0 implementations use pretrained ImageNet backbones with frozen feature extractors and trainable classification heads.

The GoogLeNet implementation is a lightweight GoogLeNet-inspired architecture rather than a claim of reproducing every detail of the original GoogLeNet network.

All models are configured for four-class classification.

---

## Preprocessing Pipelines

Three preprocessing approaches are evaluated.

### 1. Basic

The baseline pipeline preserves the decoded and resized RGB image without additional image enhancement or augmentation.

### 2. Enhanced

The enhanced pipeline uses training-time augmentation:

- Random rotation
- Random horizontal flip
- Random zoom
- Random translation
- Random brightness
- Random contrast

### 3. Advanced

The advanced pipeline combines image enhancement with training-time augmentation.

Image enhancement:

- Contrast Limited Adaptive Histogram Equalization (CLAHE)
- Gamma correction

Additional augmentation:

- Random rotation
- Random horizontal flip
- Random zoom
- Random translation
- Random brightness
- Random contrast

CLAHE and gamma correction are implemented using OpenCV. The advanced pipeline uses a TensorFlow-compatible wrapper around the OpenCV operations.

Validation and test data are not subjected to random training augmentation.

Architecture-specific input normalization is applied separately.

---

## Experimental Configuration

The experiments use a common configuration.

| Parameter | Value |
|---|---|
| Image dimensions | 224 × 224 |
| Color channels | 3 (RGB) |
| Number of classes | 4 |
| Batch size | 8 |
| Maximum epochs | 30 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Random seed | 42 |
| Mixed precision | mixed_float16 |
| Early stopping patience | 7 |
| Learning-rate reduction patience | 3 |
| Checkpoint monitoring | Validation loss |
| Evaluation split | Test |

Early stopping may terminate training before the maximum epoch count.

The framework uses deterministic-operation settings where supported and configures GPU memory growth when a compatible GPU is available.

---

## Project Structure

```text
Poultry-Disease-Classification/
│
├── config.py
├── main.py
├── requirements.txt
├── README.md
│
├── models/
│   ├── cnn.py
│   ├── lenet.py
│   ├── alexnet.py
│   ├── googlenet.py
│   ├── vgg16.py
│   ├── inceptionv3.py
│   ├── resnet50.py
│   ├── densenet121.py
│   ├── mobilenetv2.py
│   └── efficientnetb0.py
│
├── preprocessing/
│   ├── basic.py
│   ├── enhanced.py
│   └── advanced.py
│
├── utils/
│   ├── model_registry.py
│   ├── dataset_builder.py
│   ├── training.py
│   ├── evaluation.py
│   ├── callbacks.py
│   └── experiment.py
│
├── scripts/
│   ├── activate_tf_gpu.sh
│   ├── aggregate_results.py
│   └── create_visual_report.py
│
├── results/
│   ├── dataset_analysis/
│   └── final_analysis/
│       ├── master_results.csv
│       ├── master_results.xlsx
│       └── figures/
│
└── dataset/
    └── original/
        └── data/
            └── data/
                ├── train/
                ├── val/
                └── test/
```

Generated checkpoints, intermediate experiment outputs, and benchmark logs are excluded from version control.

---

## Installation

### Requirements

- Python 3.12 (tested project environment)
- TensorFlow 2.21.0
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- OpenPyXL

### 1. Clone the repository

```bash
git clone https://github.com/Avani-158/Poultry-Disease-Classification.git

cd Poultry-Disease-Classification
```

### 2. Create a virtual environment

```bash
python3.12 -m venv .venv

source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip

python -m pip install -r requirements.txt
```

If you use `uv`, you can instead run:

```bash
uv pip install -r requirements.txt
```

### 4. Prepare the dataset

Download the dataset from Kaggle:

https://www.kaggle.com/datasets/chandrashekarnatesh/poultry-diseases

Place the dataset in the directory expected by `config.py`:

```text
dataset/original/data/data/
```

The final dataset analysis manifests must also be available under:

```text
results/dataset_analysis/
```

In particular, the dataset builder requires:

```text
final_train_manifest.csv
final_validation_manifest.csv
final_test_manifest.csv
```

The repository includes the finalized manifests and dataset analysis artifacts. The original image dataset is not included.

---

## GPU Configuration

GPU execution is recommended for large-scale experiments.

Check NVIDIA driver availability:

```bash
nvidia-smi
```

For Linux systems with a supported NVIDIA GPU, install TensorFlow with its CUDA dependencies using the official GPU installation option:

```bash
python -m pip install "tensorflow[and-cuda]==2.21.0"
```

Verify TensorFlow GPU detection:

```bash
python -c "import tensorflow as tf; print(tf.config.list_physical_devices('GPU'))"
```

If using the project's tested local GPU environment, the helper script can configure its NVIDIA library paths:

```bash
source .venv/bin/activate

source scripts/activate_tf_gpu.sh
```

The helper script is specific to the tested virtual-environment layout. Other systems may require different CUDA and cuDNN configuration.

Official installation guide:

https://www.tensorflow.org/install/pip

---

## Running Experiments

The experiment runner supports individual experiments, model-wise execution, preprocessing-wise execution, and complete benchmark execution.

### Run all 30 experiments

```bash
python main.py
```

This starts all configured model-preprocessing combinations with fresh run IDs.

### Run one model with one preprocessing pipeline

```bash
python main.py --model cnn --preprocessing basic
```

### Run one model with all preprocessing pipelines

```bash
python main.py --model resnet50
```

### Run all models with one preprocessing pipeline

```bash
python main.py --preprocessing advanced
```

### Available model names

```text
cnn
lenet
alexnet
googlenet
vgg16
inceptionv3
resnet50
densenet121
mobilenetv2
efficientnetb0
```

### Available preprocessing names

```text
basic
enhanced
advanced
```

**Important:** Running `python main.py` starts fresh experiments. It does not automatically skip previously completed configurations.

---

## Experiment Recovery

Each experiment receives a unique run ID.

Experiment artifacts are organized by model, preprocessing pipeline, and run ID.

The framework includes checkpointing and recovery support through:

- Best-model checkpoints.
- TensorFlow BackupAndRestore.
- Training CSV logs.
- Callback-state persistence.
- Experiment metadata and status records.
- Configuration validation during recovery.

To resume a specific interrupted experiment:

```bash
python main.py \
    --model cnn \
    --preprocessing basic \
    --resume RUN_ID
```

Replace `RUN_ID` with the actual incomplete experiment run ID.

Resume only an interrupted experiment whose checkpoint and recovery artifacts are available. Do not use a completed run as a substitute for a fresh experiment.

---

## Evaluation Metrics

The framework evaluates:

### Classification metrics

- Accuracy
- Macro precision
- Macro recall
- Macro F1-score
- Weighted precision
- Weighted recall
- Weighted F1-score
- Per-class precision, recall, and F1-score

### Computational metrics

- Training duration
- Evaluation duration
- Total experiment duration
- Inference latency
- Average batch latency
- Per-image latency
- Inference throughput

### Visual evaluation

- Training accuracy curves
- Training loss curves
- Confusion matrices
- Normalized confusion matrices
- Model comparison plots
- Preprocessing comparison plots

Macro F1 is particularly useful for this dataset because it gives equal importance to each class despite the imbalanced test distribution.

---

## Experimental Results

All 30 model-preprocessing experiments were completed using the configured test split and random seed 42.

### Best configurations

| Model | Preprocessing | Accuracy | Macro F1 |
|---|---|---:|---:|
| GoogLeNet | Advanced | 95.51% | **94.85%** |
| GoogLeNet | Basic | 95.26% | 94.27% |
| GoogLeNet | Enhanced | 94.93% | 93.92% |
| EfficientNetB0 | Basic | 95.26% | 93.89% |
| EfficientNetB0 | Enhanced | **95.59%** | 93.81% |
| ResNet50 | Basic | 94.76% | 93.34% |
| ResNet50 | Enhanced | 94.59% | 93.24% |
| EfficientNetB0 | Advanced | 95.01% | 92.93% |
| DenseNet121 | Basic | 94.18% | 92.80% |
| DenseNet121 | Enhanced | 93.93% | 92.51% |

### Key findings

**Highest macro F1:** GoogLeNet with Advanced preprocessing achieved a macro F1-score of 94.85% and accuracy of 95.51%.

**Highest accuracy:** EfficientNetB0 with Enhanced preprocessing achieved 95.59% accuracy.

**Competitive baseline:** GoogLeNet with Basic preprocessing achieved 95.26% accuracy and 94.27% macro F1, demonstrating that additional preprocessing does not necessarily improve every architecture.

**Class-wise performance:** The best macro-F1 configuration achieved the following test results:

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Coccidiosis | 98.88% | 98.06% | 98.47% |
| Healthy | 92.93% | 95.00% | 93.96% |
| New Castle Disease | 94.94% | 89.29% | 92.02% |
| Salmonella | 94.96% | 94.96% | 94.96% |

New Castle Disease has fewer test samples than the other classes, so its metrics should be interpreted with that limitation in mind.

### Efficiency comparison

GoogLeNet Advanced:

- Training duration: approximately 3,080 seconds.
- Inference throughput: approximately 92.27 images/second.
- Macro F1: 94.85%.

EfficientNetB0 Basic:

- Training duration: approximately 265 seconds.
- Inference throughput: approximately 7.34 images/second.
- Macro F1: 93.89%.

These results illustrate that the highest classification score and the most computationally efficient configuration are not necessarily the same.

**Research caveat:** Each configuration was evaluated in one completed run with seed 42. The results are descriptive and do not establish statistical significance or performance across multiple random seeds.

---

## Visual Analysis

The final analysis directory contains eleven figures:

| Figure | Description |
|---|---|
| 01 | Top 10 configurations by macro F1 |
| 02 | Model-preprocessing performance heatmap |
| 03 | Best configuration class-wise metrics |
| 04 | Performance versus training time |
| 05 | Preprocessing comparison |
| 06 | Comparison of all experiments |
| 07 | Dataset class distribution |
| 08 | Best configuration confusion matrix |
| 09 | Training and validation curves |
| 10 | Inference efficiency |
| 11 | Preprocessing impact by architecture |

All figures are stored in:

```text
results/final_analysis/figures/
```

The consolidated experimental results are available in:

```text
results/final_analysis/master_results.csv

results/final_analysis/master_results.xlsx
```

To regenerate the analysis after completing the experiments:

```bash
python scripts/aggregate_results.py

python scripts/create_visual_report.py
```

---

## Reproducibility

The project includes several mechanisms to support reproducible experimentation:

- Fixed random seed.
- Deterministic TensorFlow operations where supported.
- Fixed image dimensions.
- Shared train, validation, and test manifests.
- Architecture-specific normalization.
- Consistent evaluation procedures.
- Unique experiment run IDs.
- Run-specific logs and checkpoints.
- Configuration validation during recovery.
- Consolidated experiment results.

For stronger statistical conclusions, future evaluations should repeat configurations across multiple random seeds and report mean and standard deviation.

---

## Limitations

1. The test dataset is class-imbalanced.
2. Only one random seed was used for the reported benchmark.
3. Exact duplicate detection does not establish the absence of all perceptual near-duplicates.
4. Some architectures use frozen pretrained backbones rather than full fine-tuning.
5. Advanced preprocessing includes CPU-based OpenCV operations, which can affect throughput.
6. The reported results are specific to the dataset, split, environment, and experimental configuration used in this study.
7. Model performance on external poultry datasets has not been established by these experiments.

---

## Future Work

Potential extensions include:

- Repeated experiments across multiple random seeds.
- Statistical significance testing.
- External dataset validation.
- Fine-tuning pretrained architectures.
- Hyperparameter optimization.
- Class imbalance handling.
- Explainable AI using Grad-CAM.
- Model quantization and deployment optimization.
- Real-time poultry disease classification.

---

## Author

**Avani Mittal**

B.E. Computer Science Engineering — AI & ML

GitHub: [Avani-158](https://github.com/Avani-158)

LinkedIn: [Avani Mittal](https://www.linkedin.com/in/avani-mittal-93011237a/)

---

## License

Add an appropriate license before redistributing or reusing this project. If no license is provided, the repository should not be assumed to grant permission for reuse.
