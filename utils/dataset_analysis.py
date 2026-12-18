
"""
=========================================================
Dataset Analysis
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models
Dataset : Poultry Disease Classification

Coordinates dataset analysis and generates summary
files and a comprehensive dataset report.
=========================================================
"""

from datetime import datetime

import pandas as pd

from config import DATASET_ANALYSIS_DIR
from utils.dataset_loader import DatasetLoader
from utils.image_analysis import ImageAnalysis


class DatasetAnalysis:
    """Coordinate dataset validation, analysis and reporting."""

    REQUIRED_COLUMNS = ["Train", "Validation", "Test", "Total"]

    def __init__(self):
        self.loader = DatasetLoader()
        self.image_analysis = ImageAnalysis()

        DATASET_ANALYSIS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

    # =====================================================
    # Validate Summary
    # =====================================================

    def _validate_summary(self, summary):
        """Validate the dataset summary returned by DatasetLoader."""

        if not isinstance(summary, pd.DataFrame):
            raise TypeError(
                "Dataset summary must be a pandas DataFrame."
            )

        if summary.empty:
            raise ValueError(
                "Dataset summary is empty. No classes were found."
            )

        missing_columns = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in summary.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Dataset summary is missing columns: {missing_columns}"
            )

        if summary.index.has_duplicates:
            raise ValueError(
                "Dataset summary contains duplicate class names."
            )

        if summary.index.isna().any():
            raise ValueError(
                "Dataset summary contains missing class names."
            )

        for column in self.REQUIRED_COLUMNS:
            summary[column] = pd.to_numeric(
                summary[column],
                errors="raise",
            )

            if summary[column].isna().any():
                raise ValueError(
                    f"Column '{column}' contains missing values."
                )

            if (summary[column] < 0).any():
                raise ValueError(
                    f"Column '{column}' contains negative image counts."
                )

            if not (summary[column] % 1 == 0).all():
                raise ValueError(
                    f"Column '{column}' contains non-integer image counts."
                )

        calculated_total = (
            summary["Train"]
            + summary["Validation"]
            + summary["Test"]
        )

        if not calculated_total.equals(summary["Total"]):
            raise ValueError(
                "Dataset summary has inconsistent totals. "
                "Train + Validation + Test must equal Total "
                "for every class."
            )

        if summary["Total"].sum() == 0:
            raise ValueError(
                "The dataset contains zero images."
            )

        return summary

    # =====================================================
    # Generate Dataset Summary CSV
    # =====================================================

    def generate_dataset_summary(self):
        """Generate and save per-class image counts."""

        summary = self.loader.dataset_summary()

        summary = self._validate_summary(summary)

        output_path = (
            DATASET_ANALYSIS_DIR / "dataset_summary.csv"
        )

        summary.to_csv(
            output_path,
            index=True,
            index_label="Class",
        )

        print(f"\nDataset summary saved to: {output_path}")

        return summary

    # =====================================================
    # Calculate Dataset Statistics
    # =====================================================

    def _calculate_statistics(self, summary):
        """Calculate dataset size and class distribution statistics."""

        total_train = int(summary["Train"].sum())
        total_val = int(summary["Validation"].sum())
        total_test = int(summary["Test"].sum())
        total_images = int(summary["Total"].sum())

        class_counts = summary["Total"]

        largest_class = int(class_counts.max())
        smallest_class = int(class_counts.min())

        imbalance_ratio = (
            largest_class / smallest_class
            if smallest_class > 0
            else None
        )

        return {
            "number_of_classes": len(summary),
            "total_train": total_train,
            "total_validation": total_val,
            "total_test": total_test,
            "total_images": total_images,
            "train_percentage": total_train / total_images * 100,
            "validation_percentage": total_val / total_images * 100,
            "test_percentage": total_test / total_images * 100,
            "largest_class": largest_class,
            "smallest_class": smallest_class,
            "imbalance_ratio": imbalance_ratio,
        }

    # =====================================================
    # Generate Dataset Report
    # =====================================================

    def generate_dataset_report(self, summary):
        """Generate a detailed text report of dataset statistics."""

        summary = self._validate_summary(summary)

        stats = self._calculate_statistics(summary)

        report = []

        report.append("=" * 75)
        report.append("POULTRY DISEASE DATASET REPORT")
        report.append("=" * 75)

        report.append("")
        report.append(
            f"Generated On       : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )

        report.append("")
        report.append("=" * 75)
        report.append("DATASET OVERVIEW")
        report.append("=" * 75)

        report.append(
            f"Number of Classes  : {stats['number_of_classes']}"
        )

        report.append(
            f"Total Images       : {stats['total_images']:,}"
        )

        report.append(
            f"Training Images    : {stats['total_train']:,} "
            f"({stats['train_percentage']:.2f}%)"
        )

        report.append(
            f"Validation Images  : {stats['total_validation']:,} "
            f"({stats['validation_percentage']:.2f}%)"
        )

        report.append(
            f"Testing Images     : {stats['total_test']:,} "
            f"({stats['test_percentage']:.2f}%)"
        )

        report.append("")
        report.append("=" * 75)
        report.append("CLASS DISTRIBUTION")
        report.append("=" * 75)

        for class_name, row in summary.iterrows():

            class_percentage = (
                row["Total"] / stats["total_images"] * 100
            )

            report.append(
                f"{class_name}: "
                f"{int(row['Total']):,} images "
                f"({class_percentage:.2f}%)"
            )

        report.append("")
        report.append("=" * 75)
        report.append("CLASS IMBALANCE ANALYSIS")
        report.append("=" * 75)

        report.append(
            f"Largest Class Count  : {stats['largest_class']:,}"
        )

        report.append(
            f"Smallest Class Count : {stats['smallest_class']:,}"
        )

        if stats["imbalance_ratio"] is None:
            report.append(
                "Imbalance Ratio      : Undefined "
                "(at least one class contains zero images)"
            )
        else:
            report.append(
                f"Imbalance Ratio      : "
                f"{stats['imbalance_ratio']:.2f}:1"
            )

        report.append(
            "Note: Imbalance ratio is calculated using total "
            "images per class."
        )

        report.append("")
        report.append("=" * 75)
        report.append("IMAGES PER CLASS AND SPLIT")
        report.append("=" * 75)

        report.append(
            summary.to_string(
                formatters={
                    column: lambda value: f"{int(value):,}"
                    for column in self.REQUIRED_COLUMNS
                }
            )
        )

        report.append("")
        report.append("=" * 75)
        report.append("EXPECTED ANALYSIS OUTPUTS")
        report.append("=" * 75)

        expected_files = [
            "dataset_summary.csv",
            "dataset_report.txt",
            "class_distribution.png",
            "image_resolution_distribution.png",
            "image_formats.png",
            "sample_images_train.png",
            "sample_images_validation.png",
            "sample_images_test.png",
            "image_resolution.csv",
            "image_formats.csv",
        ]

        for filename in expected_files:
            report.append(f"- {filename}")

        report.append("")
        report.append("=" * 75)
        report.append("END OF REPORT")
        report.append("=" * 75)

        report_path = (
            DATASET_ANALYSIS_DIR / "dataset_report.txt"
        )

        with open(
            report_path,
            "w",
            encoding="utf-8",
        ) as file:
            file.write("\n".join(report))

        print(
            f"\nDataset report generated successfully: {report_path}"
        )

        return report_path

    # =====================================================
    # Run Complete Analysis
    # =====================================================

    def run_complete_analysis(self):
        """Execute the complete dataset analysis workflow."""

        print("=" * 75)
        print("RUNNING DATASET ANALYSIS")
        print("=" * 75)

        # Step 1: Validate dataset directories.
        print("\n[1/6] Validating dataset...")

        self.loader.validate_dataset()

        # Step 2: Generate image-count summary.
        print("\n[2/6] Generating dataset summary...")

        summary = self.generate_dataset_summary()

        # Step 3: Analyze class distribution.
        print("\n[3/6] Plotting class distribution...")

        self.image_analysis.plot_class_distribution()

        # Step 4: Analyze image resolutions.
        print("\n[4/6] Analyzing image resolutions...")

        self.image_analysis.plot_resolution_distribution()

        # Step 5: Analyze image formats.
        print("\n[5/6] Analyzing image formats...")

        self.image_analysis.plot_image_formats()

        # Step 6: Save representative sample images.
        print("\n[6/6] Saving sample images...")

        self.image_analysis.save_sample_images()

        # Generate final report.
        self.generate_dataset_report(summary)

        print("\n" + "=" * 75)
        print("DATASET ANALYSIS COMPLETED SUCCESSFULLY")
        print("=" * 75)

        return summary
