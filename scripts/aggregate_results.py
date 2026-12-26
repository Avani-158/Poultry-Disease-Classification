
from pathlib import Path
import csv
import json
import sys
import math

from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.chart import BarChart, Reference
from openpyxl.utils import get_column_letter


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

EXPERIMENTS_DIR = PROJECT_ROOT / "results" / "experiments"
METADATA_DIR = PROJECT_ROOT / "results" / "experiment_metadata"
OUTPUT_DIR = PROJECT_ROOT / "results" / "final_analysis"

MODELS = [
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

PIPELINES = ["basic", "enhanced", "advanced"]

CLASS_NAMES = [
    "Coccidiosis",
    "Healthy",
    "New Castle Disease",
    "Salmonella",
]

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# HELPERS
# ============================================================

def read_json(path):
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def safe_float(value):
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def find_classification_report(path):
    if not path.exists():
        return {}

    report = read_json(path)

    # Supports the usual sklearn classification_report format.
    if isinstance(report, dict):
        return report

    return {}


def find_training_history(path):
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        return {}

    val_acc = [
        safe_float(row.get("val_accuracy"))
        for row in rows
    ]

    val_loss = [
        safe_float(row.get("val_loss"))
        for row in rows
    ]

    valid_acc = [x for x in val_acc if x is not None]
    valid_loss = [x for x in val_loss if x is not None]

    best_acc = max(valid_acc) if valid_acc else None
    best_loss = min(valid_loss) if valid_loss else None

    return {
        "epochs_logged": len(rows),
        "best_validation_accuracy": best_acc,
        "best_validation_loss": best_loss,
    }


def get_status(model, pipeline, run_id):
    path = (
        METADATA_DIR
        / f"{model}_{pipeline}"
        / run_id
        / "status.json"
    )

    if not path.exists():
        return "MISSING_STATUS"

    try:
        data = read_json(path)
        return data.get("status", data.get("state", "UNKNOWN"))
    except Exception:
        return "INVALID_STATUS"


# ============================================================
# COLLECT RESULTS
# ============================================================

results = []
class_results = []
audit = []

for model in MODELS:
    for pipeline in PIPELINES:

        experiment_name = f"{model}_{pipeline}"
        experiment_dir = EXPERIMENTS_DIR / experiment_name

        valid_runs = []

        if experiment_dir.exists():
            for run_dir in sorted(experiment_dir.glob("run_*")):

                metrics_file = (
                    run_dir / "evaluation" / "metrics.json"
                )

                if not metrics_file.exists():
                    continue

                status = get_status(
                    model,
                    pipeline,
                    run_dir.name,
                )

                if str(status).lower() == "completed":
                    valid_runs.append(run_dir)

        if len(valid_runs) != 1:
            audit.append({
                "experiment": experiment_name,
                "valid_completed_runs": len(valid_runs),
                "result": "PASS" if len(valid_runs) == 1 else "REVIEW",
            })

            print(
                f"REVIEW: {experiment_name}: "
                f"{len(valid_runs)} completed evaluation run(s)"
            )
            continue

        run_dir = valid_runs[0]

        metrics_file = (
            run_dir / "evaluation" / "metrics.json"
        )

        report_file = (
            run_dir / "evaluation" / "classification_report.json"
        )

        history_file = (
            run_dir / "logs" / "training_log.csv"
        )

        metrics = read_json(metrics_file)
        report = find_classification_report(report_file)
        history = find_training_history(history_file)

        row = {
            "model": model,
            "preprocessing": pipeline,
            "run_id": run_dir.name,

            "accuracy": safe_float(metrics.get("accuracy")),
            "macro_precision": safe_float(metrics.get("macro_precision")),
            "macro_recall": safe_float(metrics.get("macro_recall")),
            "macro_f1": safe_float(metrics.get("macro_f1")),

            "weighted_precision": safe_float(metrics.get("weighted_precision")),
            "weighted_recall": safe_float(metrics.get("weighted_recall")),
            "weighted_f1": safe_float(metrics.get("weighted_f1")),

            "test_samples": metrics.get("test_samples"),

            "training_time_seconds": safe_float(
                metrics.get("training_time_seconds")
            ),

            "evaluation_time_seconds": safe_float(
                metrics.get("evaluation_time_seconds")
            ),

            "total_experiment_time_seconds": safe_float(
                metrics.get("total_experiment_time_seconds")
            ),

            "inference_time_seconds": safe_float(
                metrics.get("total_inference_time_seconds")
            ),

            "latency_ms_per_image": safe_float(
                metrics.get(
                    "average_inference_latency_milliseconds_per_image"
                )
            ),

            "throughput_images_per_second": safe_float(
                metrics.get("inference_throughput_images_per_second")
            ),

            "epochs_logged": history.get("epochs_logged"),
            "best_validation_accuracy": history.get(
                "best_validation_accuracy"
            ),
            "best_validation_loss": history.get(
                "best_validation_loss"
            ),

            "random_seed": metrics.get("random_seed"),
            "status": "completed",
        }

        results.append(row)

        # Class-wise metrics
        for class_name in CLASS_NAMES:
            class_data = report.get(class_name, {})

            if isinstance(class_data, dict):
                class_results.append({
                    "model": model,
                    "preprocessing": pipeline,
                    "class": class_name,
                    "precision": safe_float(
                        class_data.get("precision")
                    ),
                    "recall": safe_float(
                        class_data.get("recall")
                    ),
                    "f1_score": safe_float(
                        class_data.get("f1-score")
                    ),
                    "support": class_data.get("support"),
                })

        audit.append({
            "experiment": experiment_name,
            "run_id": run_dir.name,
            "valid_completed_runs": 1,
            "result": "PASS",
        })

        print(f"COLLECTED: {experiment_name} | {run_dir.name}")


# ============================================================
# VALIDATION
# ============================================================

if len(results) != 30:
    print(
        f"\nERROR: Expected 30 valid completed experiments, "
        f"but collected {len(results)}."
    )
    print("Review the experiment folders and metadata.")
    sys.exit(1)

required_metrics = [
    "accuracy",
    "macro_precision",
    "macro_recall",
    "macro_f1",
    "weighted_f1",
]

for row in results:
    missing = [
        metric for metric in required_metrics
        if row[metric] is None
    ]

    if missing:
        raise ValueError(
            f"Missing metrics for {row['model']}_"
            f"{row['preprocessing']}: {missing}"
        )

print("\nAll 30 experiments passed aggregation validation.")


# ============================================================
# CSV EXPORT
# ============================================================

csv_path = OUTPUT_DIR / "master_results.csv"

with csv_path.open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(
        file,
        fieldnames=list(results[0].keys()),
    )
    writer.writeheader()
    writer.writerows(results)


# ============================================================
# SUMMARY TABLES
# ============================================================

def summarize(rows, group_key):
    summaries = []

    groups = sorted(set(row[group_key] for row in rows))

    for group in groups:
        subset = [
            row for row in rows
            if row[group_key] == group
        ]

        summary = {group_key: group, "experiments": len(subset)}

        for metric in [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "weighted_f1",
            "training_time_seconds",
            "throughput_images_per_second",
        ]:
            values = [
                row[metric] for row in subset
                if row[metric] is not None
            ]

            summary[f"mean_{metric}"] = (
                sum(values) / len(values) if values else None
            )

        summaries.append(summary)

    return summaries


model_summary = summarize(results, "model")
pipeline_summary = summarize(results, "preprocessing")


# ============================================================
# EXCEL EXPORT
# ============================================================

workbook = Workbook()

def add_sheet(title, rows):
    sheet = workbook.create_sheet(title)

    if not rows:
        return sheet

    headers = list(rows[0].keys())
    sheet.append(headers)

    for row in rows:
        sheet.append([row.get(header) for header in headers])

    sheet.freeze_panes = "A2"
    sheet.auto_filter.ref = sheet.dimensions

    for cell in sheet[1]:
        cell.font = Font(bold=True, color="FFFFFF")
        cell.fill = PatternFill(
            "solid",
            fgColor="1F4E78",
        )
        cell.alignment = Alignment(
            horizontal="center",
            vertical="center",
        )

    for column in sheet.columns:
        max_length = max(
            len(str(cell.value or ""))
            for cell in column
        )
        sheet.column_dimensions[
            get_column_letter(column[0].column)
        ].width = min(max_length + 3, 38)

    return sheet


# Main results
main_sheet = workbook.active
main_sheet.title = "All Experiments"

headers = list(results[0].keys())
main_sheet.append(headers)

for row in results:
    main_sheet.append([row.get(header) for header in headers])

main_sheet.freeze_panes = "A2"
main_sheet.auto_filter.ref = main_sheet.dimensions

for cell in main_sheet[1]:
    cell.font = Font(bold=True, color="FFFFFF")
    cell.fill = PatternFill("solid", fgColor="1F4E78")

for column in main_sheet.columns:
    max_length = max(
        len(str(cell.value or ""))
        for cell in column
    )
    main_sheet.column_dimensions[
        get_column_letter(column[0].column)
    ].width = min(max_length + 3, 38)


add_sheet("Model Summary", model_summary)
add_sheet("Pipeline Summary", pipeline_summary)
add_sheet("Class Metrics", class_results)
add_sheet("Experiment Audit", audit)


# Rankings by macro F1
ranking = sorted(
    results,
    key=lambda row: row["macro_f1"],
    reverse=True,
)

ranking_rows = []

for rank, row in enumerate(ranking, start=1):
    ranking_rows.append({
        "rank": rank,
        "model": row["model"],
        "preprocessing": row["preprocessing"],
        "accuracy": row["accuracy"],
        "macro_f1": row["macro_f1"],
        "weighted_f1": row["weighted_f1"],
        "training_time_seconds": row["training_time_seconds"],
    })

ranking_sheet = add_sheet("Macro F1 Ranking", ranking_rows)

# Add accuracy and macro-F1 charts
for sheet_name, metric_name, chart_title in [
    ("Model Summary", "mean_macro_f1", "Mean Macro F1 by Model"),
    ("Pipeline Summary", "mean_macro_f1", "Mean Macro F1 by Pipeline"),
]:
    sheet = workbook[sheet_name]
    metric_col = next(
        i for i, cell in enumerate(sheet[1], start=1)
        if cell.value == metric_name
    )

    chart = BarChart()
    chart.title = chart_title
    chart.y_axis.title = "Score"
    chart.x_axis.title = sheet_name

    data = Reference(
        sheet,
        min_col=metric_col,
        min_row=1,
        max_row=sheet.max_row,
    )

    categories = Reference(
        sheet,
        min_col=1,
        min_row=2,
        max_row=sheet.max_row,
    )

    chart.add_data(data, titles_from_data=True)
    chart.set_categories(categories)
    chart.height = 8
    chart.width = 16

    sheet.add_chart(chart, "J2")


xlsx_path = OUTPUT_DIR / "master_results.xlsx"
workbook.save(xlsx_path)


# ============================================================
# FINAL REPORT
# ============================================================

best = ranking[0]

print("\n" + "=" * 60)
print("RESEARCH EXPERIMENT AGGREGATION COMPLETE")
print("=" * 60)

print(f"Experiments collected: {len(results)}/30")
print(f"Experiments passed audit: {sum(x['result'] == 'PASS' for x in audit)}")

print("\nTop experiment by Macro F1:")
print(f"Model: {best['model']}")
print(f"Pipeline: {best['preprocessing']}")
print(f"Accuracy: {best['accuracy']:.4f}")
print(f"Macro F1: {best['macro_f1']:.4f}")

print("\nFiles generated:")
print(csv_path)
print(xlsx_path)

print("\nNote: Ranking is descriptive, not statistical significance testing.")
