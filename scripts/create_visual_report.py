
from pathlib import Path
import warnings
import re

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


# ============================================================
# 1. PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "final_analysis"
EXPERIMENTS = ROOT / "results" / "experiments"
ANALYSIS = ROOT / "results" / "dataset_analysis"

CSV_FILE = RESULTS / "master_results.csv"
EXCEL_FILE = RESULTS / "master_results.xlsx"

FIGURES = RESULTS / "figures"
FIGURES.mkdir(parents=True, exist_ok=True)

DPI = 300

CLASS_NAMES = [
    "Coccidiosis",
    "Healthy",
    "New Castle Disease",
    "Salmonella",
]

PIPELINE_ORDER = ["basic", "enhanced", "advanced"]

MODEL_ORDER = [
    "cnn", "lenet", "alexnet", "googlenet", "vgg16",
    "inceptionv3", "resnet50", "densenet121",
    "mobilenetv2", "efficientnetb0",
]

plt.rcParams.update({
    "figure.dpi": 130,
    "savefig.dpi": DPI,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ============================================================
# 2. LOAD AND VALIDATE MASTER RESULTS
# ============================================================

if not CSV_FILE.exists():
    raise FileNotFoundError(f"Missing master results: {CSV_FILE}")

df = pd.read_csv(CSV_FILE)

required_columns = {
    "model",
    "preprocessing",
    "accuracy",
    "macro_f1",
}

missing = required_columns - set(df.columns)

if missing:
    raise ValueError(f"Missing columns in master CSV: {sorted(missing)}")

if len(df) != 30:
    warnings.warn(f"Expected 30 experiments, found {len(df)}.")

if df.duplicated(["model", "preprocessing"]).any():
    raise ValueError("Duplicate model/preprocessing configurations found.")

df["model"] = df["model"].astype(str).str.lower()
df["preprocessing"] = df["preprocessing"].astype(str).str.lower()

for col in ["accuracy", "macro_f1"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if df[["accuracy", "macro_f1"]].isna().any().any():
    raise ValueError("Accuracy or Macro F1 contains missing/non-numeric values.")

df["configuration"] = (
    df["model"].str.upper()
    + " + "
    + df["preprocessing"].str.capitalize()
)

df["accuracy_percent"] = df["accuracy"] * 100
df["macro_f1_percent"] = df["macro_f1"] * 100

if "training_time_seconds" in df.columns:
    df["training_time_seconds"] = pd.to_numeric(
        df["training_time_seconds"], errors="coerce"
    )
    df["training_time_minutes"] = df["training_time_seconds"] / 60

best = df.loc[df["macro_f1"].idxmax()]

print(f"Loaded {len(df)} experiment configurations.")


# ============================================================
# 3. COMMON FUNCTIONS
# ============================================================

def save_figure(name):
    plt.tight_layout()
    path = FIGURES / name
    plt.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close()
    print("Saved:", path)


def experiment_directory(row):
    """
    Resolve the actual experiment run directory.
    Prefer the run_id recorded in master_results.csv.
    """
    model = str(row["model"])
    pipeline = str(row["preprocessing"])

    candidates = []

    if "run_id" in row.index and pd.notna(row["run_id"]):
        candidates.append(
            EXPERIMENTS / f"{model}_{pipeline}" / str(row["run_id"])
        )

    parent = EXPERIMENTS / f"{model}_{pipeline}"

    if parent.exists():
        candidates.extend(
            sorted(
                parent.glob("run_*"),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        )

    for candidate in candidates:
        if candidate.exists():
            return candidate

    return None


def get_run_file(row, relative_path):
    run_dir = experiment_directory(row)

    if run_dir is None:
        return None

    path = run_dir / relative_path
    return path if path.exists() else None


def read_numeric_matrix(path):
    """
    Read a confusion matrix CSV with or without row/column labels.
    """
    raw = pd.read_csv(path, index_col=0)

    numeric = raw.apply(pd.to_numeric, errors="coerce")

    if numeric.isna().any().any():
        raw = pd.read_csv(path)
        numeric = raw.apply(pd.to_numeric, errors="coerce")

    numeric = numeric.dropna(axis=0, how="all")
    numeric = numeric.dropna(axis=1, how="all")

    if numeric.isna().any().any():
        raise ValueError(f"Non-numeric confusion matrix: {path}")

    return numeric.to_numpy(dtype=float)


def normalize_name(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


# ============================================================
# FIGURE 1: TOP 10 CONFIGURATIONS BY MACRO F1
# ============================================================

top10 = df.nlargest(10, "macro_f1").sort_values("macro_f1")

fig, ax = plt.subplots(figsize=(12, 7))

bars = ax.barh(
    top10["configuration"],
    top10["macro_f1_percent"],
)

ax.set_title("Top 10 Model Configurations by Macro F1")
ax.set_xlabel("Macro F1 (%)")
ax.set_xlim(0, 105)
ax.grid(axis="x", alpha=0.25)

for bar, value in zip(bars, top10["macro_f1_percent"]):
    ax.text(
        value + 0.5,
        bar.get_y() + bar.get_height() / 2,
        f"{value:.2f}%",
        va="center",
        fontsize=9,
    )

save_figure("01_top10_macro_f1.png")


# ============================================================
# FIGURE 2: MODEL × PREPROCESSING HEATMAP
# ============================================================

heatmap = df.pivot(
    index="model",
    columns="preprocessing",
    values="macro_f1_percent",
)

available_models = [m for m in MODEL_ORDER if m in heatmap.index]
heatmap = heatmap.reindex(available_models)

available_pipelines = [
    p for p in PIPELINE_ORDER if p in heatmap.columns
]
heatmap = heatmap.reindex(columns=available_pipelines)

fig, ax = plt.subplots(figsize=(10, 8))

im = ax.imshow(
    heatmap.values,
    aspect="auto",
    cmap="YlGn",
    vmin=0,
    vmax=100,
)

ax.set_xticks(range(len(heatmap.columns)))
ax.set_xticklabels(
    [p.capitalize() for p in heatmap.columns]
)

ax.set_yticks(range(len(heatmap.index)))
ax.set_yticklabels([m.upper() for m in heatmap.index])

ax.set_title("Macro F1: Architecture vs Preprocessing")
ax.set_xlabel("Preprocessing Pipeline")
ax.set_ylabel("Architecture")

for i in range(len(heatmap.index)):
    for j in range(len(heatmap.columns)):
        value = heatmap.iloc[i, j]

        if pd.notna(value):
            color = "black" if value >= 55 else "white"
            ax.text(
                j, i, f"{value:.2f}%",
                ha="center",
                va="center",
                color=color,
                fontweight="bold",
            )

fig.colorbar(im, ax=ax, label="Macro F1 (%)")

save_figure("02_model_preprocessing_heatmap.png")


# ============================================================
# FIGURE 3: WINNER CLASS-WISE PRECISION, RECALL AND F1
# ============================================================

if EXCEL_FILE.exists():
    class_df = pd.read_excel(
        EXCEL_FILE,
        sheet_name="Class Metrics",
    )

    winner = class_df[
        (class_df["model"].astype(str).str.lower() == best["model"])
        & (
            class_df["preprocessing"].astype(str).str.lower()
            == best["preprocessing"]
        )
    ].copy()

    if not winner.empty:
        metrics = ["precision", "recall", "f1_score"]

        x = np.arange(len(winner))
        width = 0.24

        fig, ax = plt.subplots(figsize=(12, 7))

        for i, metric in enumerate(metrics):
            values = pd.to_numeric(
                winner[metric], errors="coerce"
            ).to_numpy() * 100

            bars = ax.bar(
                x + (i - 1) * width,
                values,
                width,
                label=metric.replace("_", " ").title(),
            )

            for bar, value in zip(bars, values):
                if np.isfinite(value):
                    ax.text(
                        bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 1,
                        f"{value:.1f}",
                        ha="center",
                        fontsize=8,
                    )

        ax.set_xticks(x)
        ax.set_xticklabels(
            winner["class"], rotation=15, ha="right"
        )
        ax.set_ylim(0, 110)

        ax.set_ylabel("Score (%)")
        ax.set_title(
            f"Class-wise Performance: "
            f"{best['model'].upper()} + "
            f"{best['preprocessing'].capitalize()}"
        )

        ax.legend(ncol=3)
        ax.grid(axis="y", alpha=0.25)

        # Show class support as a second line under class names.
        if "support" in winner.columns:
            labels = [
                f"{name}\n(n={int(support)})"
                for name, support in zip(
                    winner["class"], winner["support"]
                )
            ]
            ax.set_xticklabels(labels, rotation=10, ha="right")

        save_figure("03_winner_classwise_metrics.png")
    else:
        warnings.warn("Winner class metrics not found.")
else:
    warnings.warn("Excel file unavailable; skipping Figure 3.")


# ============================================================
# FIGURE 4: MACRO F1 VS TRAINING TIME
# ============================================================

if "training_time_seconds" in df.columns:
    valid = df.dropna(
        subset=["training_time_minutes", "macro_f1_percent"]
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    scatter = ax.scatter(
        valid["training_time_minutes"],
        valid["macro_f1_percent"],
        s=75,
        c=valid["accuracy_percent"],
        cmap="viridis",
        edgecolors="black",
        linewidths=0.4,
    )

    ax.set_title("Model Performance vs Training Time")
    ax.set_xlabel("Training Time (minutes)")
    ax.set_ylabel("Macro F1 (%)")
    ax.grid(alpha=0.25)

    fig.colorbar(scatter, ax=ax, label="Accuracy (%)")

    for _, row in df.nlargest(5, "macro_f1").iterrows():
        ax.annotate(
            row["model"].upper() + "\n" + row["preprocessing"].capitalize(),
            (
                row["training_time_minutes"],
                row["macro_f1_percent"],
            ),
            xytext=(5, 7),
            textcoords="offset points",
            fontsize=8,
        )

    save_figure("04_performance_vs_training_time.png")
else:
    warnings.warn("Training time unavailable; skipping Figure 4.")


# ============================================================
# FIGURE 5: PREPROCESSING PIPELINE COMPARISON
# ============================================================

pipeline_summary = (
    df.groupby("preprocessing")[["accuracy", "macro_f1"]]
    .mean() * 100
)

pipeline_summary = pipeline_summary.reindex(
    [p for p in PIPELINE_ORDER if p in pipeline_summary.index]
)

fig, ax = plt.subplots(figsize=(10, 6))

x = np.arange(len(pipeline_summary))
width = 0.34

bars1 = ax.bar(
    x - width / 2,
    pipeline_summary["accuracy"],
    width,
    label="Accuracy",
)

bars2 = ax.bar(
    x + width / 2,
    pipeline_summary["macro_f1"],
    width,
    label="Macro F1",
)

for bars in [bars1, bars2]:
    for bar in bars:
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.4,
            f"{bar.get_height():.2f}",
            ha="center",
            fontsize=8,
        )

ax.set_xticks(x)
ax.set_xticklabels(
    [p.capitalize() for p in pipeline_summary.index]
)

ax.set_ylabel("Average Score (%)")
ax.set_ylim(0, 105)
ax.set_title(
    "Average Performance by Preprocessing Pipeline\n"
    "(Mean across 10 architectures)"
)
ax.legend()
ax.grid(axis="y", alpha=0.25)

save_figure("05_preprocessing_comparison.png")


# ============================================================
# FIGURE 6: ALL 30 EXPERIMENTS
# ============================================================

ordered = df.sort_values("macro_f1", ascending=True)

fig, ax = plt.subplots(figsize=(13, 12))

y = np.arange(len(ordered))
width = 0.36

ax.barh(
    y - width / 2,
    ordered["accuracy_percent"],
    width,
    label="Accuracy",
)

ax.barh(
    y + width / 2,
    ordered["macro_f1_percent"],
    width,
    label="Macro F1",
)

ax.set_yticks(y)
ax.set_yticklabels(ordered["configuration"])

ax.set_xlabel("Score (%)")
ax.set_xlim(0, 105)
ax.set_title("All 30 Experiments: Accuracy vs Macro F1")
ax.legend()
ax.grid(axis="x", alpha=0.25)

save_figure("06_all_experiments_comparison.png")


# ============================================================
# FIGURE 7: DATASET CLASS DISTRIBUTION
# ============================================================

manifest_files = {
    "Train": ANALYSIS / "final_train_manifest.csv",
    "Validation": ANALYSIS / "final_validation_manifest.csv",
    "Test": ANALYSIS / "final_test_manifest.csv",
}

if all(path.exists() for path in manifest_files.values()):
    counts = {}

    for split, path in manifest_files.items():
        manifest = pd.read_csv(path)

        label_column = next(
            (
                c for c in ["class_name", "class", "label"]
                if c in manifest.columns
            ),
            None,
        )

        if label_column is None:
            raise ValueError(
                f"No class/label column found in {path}"
            )

        counts[split] = manifest[label_column].value_counts()

    distribution = pd.DataFrame(counts).fillna(0)

    fig, ax = plt.subplots(figsize=(12, 7))

    x = np.arange(len(distribution))
    width = 0.24

    for i, split in enumerate(["Train", "Validation", "Test"]):
        values = distribution[split].to_numpy()

        bars = ax.bar(
            x + (i - 1) * width,
            values,
            width,
            label=split,
        )

        for bar, value in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 5,
                f"{int(value)}",
                ha="center",
                fontsize=8,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(distribution.index, rotation=10, ha="right")
    ax.set_ylabel("Number of Images")
    ax.set_title("Class Distribution Across Dataset Splits")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    save_figure("07_dataset_class_distribution.png")
else:
    warnings.warn("Dataset manifests missing; skipping Figure 7.")


# ============================================================
# FIGURE 8: WINNER CONFUSION MATRIX
# ============================================================

matrix_file = get_run_file(
    best,
    Path("evaluation") / "confusion_matrix.csv",
)

if matrix_file is not None:
    try:
        cm = read_numeric_matrix(matrix_file)

        if cm.shape[0] != cm.shape[1]:
            raise ValueError("Confusion matrix must be square.")

        if cm.shape[0] != len(CLASS_NAMES):
            raise ValueError(
                f"Expected {len(CLASS_NAMES)} classes, "
                f"found matrix shape {cm.shape}"
            )

        row_sums = cm.sum(axis=1, keepdims=True)
        normalized = np.divide(
            cm,
            row_sums,
            out=np.zeros_like(cm, dtype=float),
            where=row_sums != 0,
        ) * 100

        fig, ax = plt.subplots(figsize=(9, 8))

        im = ax.imshow(
            normalized,
            cmap="Blues",
            vmin=0,
            vmax=100,
        )

        ax.set_xticks(range(len(CLASS_NAMES)))
        ax.set_yticks(range(len(CLASS_NAMES)))
        ax.set_xticklabels(CLASS_NAMES, rotation=25, ha="right")
        ax.set_yticklabels(CLASS_NAMES)

        ax.set_xlabel("Predicted Class")
        ax.set_ylabel("True Class")
        ax.set_title(
            "Normalized Confusion Matrix\n"
            f"{best['model'].upper()} + "
            f"{best['preprocessing'].capitalize()}"
        )

        for i in range(normalized.shape[0]):
            for j in range(normalized.shape[1]):
                ax.text(
                    j, i,
                    f"{normalized[i, j]:.1f}%\n(n={int(cm[i, j])})",
                    ha="center",
                    va="center",
                    color="white" if normalized[i, j] > 55 else "black",
                    fontsize=9,
                )

        fig.colorbar(im, ax=ax, label="Percentage of True Class (%)")

        save_figure("08_winner_confusion_matrix.png")

    except Exception as exc:
        warnings.warn(f"Could not create confusion matrix: {exc}")
else:
    warnings.warn("Winner confusion matrix not found; skipping Figure 8.")


# ============================================================
# FIGURE 9: TRAINING AND VALIDATION CURVES
# ============================================================

curve_rows = []

# Plot the top three configurations by Macro F1.
for _, row in df.nlargest(3, "macro_f1").iterrows():
    log_file = get_run_file(
        row,
        Path("logs") / "training_log.csv",
    )

    if log_file is None:
        warnings.warn(
            f"Training log missing for {row['configuration']}"
        )
        continue

    history = pd.read_csv(log_file)

    history.columns = [
        str(c).strip().lower() for c in history.columns
    ]

    if not {"loss", "val_loss"}.issubset(history.columns):
        warnings.warn(f"Loss columns missing in {log_file}")
        continue

    history["epoch_number"] = np.arange(1, len(history) + 1)

    curve_rows.append((row, history))


if curve_rows:
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    for row, history in curve_rows:
        label = (
            row["model"].upper()
            + " + "
            + row["preprocessing"].capitalize()
        )

        axes[0].plot(
            history["epoch_number"],
            history["loss"],
            marker=".",
            label=label + " Train",
        )

        axes[0].plot(
            history["epoch_number"],
            history["val_loss"],
            linestyle="--",
            marker=".",
            label=label + " Validation",
        )

        if {"accuracy", "val_accuracy"}.issubset(history.columns):
            axes[1].plot(
                history["epoch_number"],
                history["accuracy"] * 100,
                marker=".",
                label=label + " Train",
            )

            axes[1].plot(
                history["epoch_number"],
                history["val_accuracy"] * 100,
                linestyle="--",
                marker=".",
                label=label + " Validation",
            )

    axes[0].set_title("Training and Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=7)

    axes[1].set_title("Training and Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=7)

    save_figure("09_training_validation_curves.png")
else:
    warnings.warn("No training histories available; skipping Figure 9.")


# ============================================================
# FIGURE 10: INFERENCE EFFICIENCY
# ============================================================

if "throughput_images_per_second" in df.columns:
    efficiency = df.copy()

    efficiency["throughput_images_per_second"] = pd.to_numeric(
        efficiency["throughput_images_per_second"],
        errors="coerce",
    )

    efficiency = efficiency.dropna(
        subset=["throughput_images_per_second"]
    )

    efficiency = efficiency[
        efficiency["throughput_images_per_second"] > 0
    ]

    efficiency = efficiency.nlargest(10, "macro_f1").copy()

    if not efficiency.empty:
        efficiency["latency_ms_per_image"] = (
            1000 / efficiency["throughput_images_per_second"]
        )

        efficiency = efficiency.sort_values(
            "throughput_images_per_second"
        )

        fig, axes = plt.subplots(1, 2, figsize=(15, 7))

        axes[0].barh(
            efficiency["configuration"],
            efficiency["throughput_images_per_second"],
        )

        axes[0].set_title("Inference Throughput")
        axes[0].set_xlabel("Images per Second")
        axes[0].grid(axis="x", alpha=0.25)

        axes[1].barh(
            efficiency["configuration"],
            efficiency["latency_ms_per_image"],
        )

        axes[1].set_title("Average Per-Image Inference Latency")
        axes[1].set_xlabel("Milliseconds per Image")
        axes[1].grid(axis="x", alpha=0.25)

        save_figure("10_inference_efficiency.png")
else:
    warnings.warn(
        "Throughput column missing; skipping Figure 10."
    )


# ============================================================
# FIGURE 11: PREPROCESSING IMPACT BY ARCHITECTURE
# ============================================================

impact = df.pivot(
    index="model",
    columns="preprocessing",
    values="macro_f1_percent",
)

if "basic" in impact.columns:
    impact = impact.reindex(
        [m for m in MODEL_ORDER if m in impact.index]
    )

    fig, ax = plt.subplots(figsize=(12, 8))

    x = np.arange(len(impact.index))

    for pipeline in ["enhanced", "advanced"]:
        if pipeline not in impact.columns:
            continue

        difference = impact[pipeline] - impact["basic"]

        ax.bar(
            x,
            difference,
            width=0.34,
            label=f"{pipeline.capitalize()} − Basic",
            alpha=0.85,
        )

        x = x + 0.36

    ax.axhline(0, linewidth=1, linestyle="--", color="black")

    ax.set_xticks(
        np.arange(len(impact.index)) + 0.18
    )

    ax.set_xticklabels(
        [m.upper() for m in impact.index],
        rotation=25,
        ha="right",
    )

    ax.set_ylabel("Change in Macro F1 (percentage points)")
    ax.set_title("Impact of Preprocessing Relative to Basic")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)

    save_figure("11_preprocessing_impact.png")
else:
    warnings.warn(
        "Basic pipeline results missing; skipping Figure 11."
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

print("\n" + "=" * 65)
print("RESEARCH VISUAL REPORT GENERATED")
print("=" * 65)

print("Total experiments:", len(df))
print("Best architecture:", best["model"])
print("Best preprocessing:", best["preprocessing"])
print(f"Best accuracy: {best['accuracy'] * 100:.2f}%")
print(f"Best Macro F1: {best['macro_f1'] * 100:.2f}%")

print("\nFigures directory:")
print(FIGURES)

print("\nGenerated figure files:")
for path in sorted(FIGURES.glob("*.png")):
    print(" -", path.name)
