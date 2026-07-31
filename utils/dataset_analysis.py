"""
=========================================================
Dataset Analysis
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models
Dataset : Poultry Disease Classification

This module coordinates all dataset analysis
and generates the final summary files.
=========================================================
"""

from pathlib import Path
import pandas as pd
from datetime import datetime

from config import DATASET_ANALYSIS_DIR
from utils.dataset_loader import DatasetLoader
from utils.image_analysis import ImageAnalysis


class DatasetAnalysis:

    def __init__(self):

        self.loader = DatasetLoader()
        self.image_analysis = ImageAnalysis()

    # =====================================================
    # Generate Dataset Summary CSV
    # =====================================================

    def generate_dataset_summary(self):

        summary = self.loader.dataset_summary()

        summary.to_csv(
            DATASET_ANALYSIS_DIR /
            "dataset_summary.csv"
        )

        return summary

    # =====================================================
    # Generate Dataset Report
    # =====================================================

    def generate_dataset_report(self,summary):

        

        total_train = summary["Train"].sum()
        total_val = summary["Validation"].sum()
        total_test = summary["Test"].sum()
        total_images = summary["Total"].sum()

        report = []

        report.append("=" * 70)
        report.append("POULTRY DISEASE DATASET REPORT")
        report.append("=" * 70)

        report.append("")
        report.append(f"Generated On : {datetime.now()}")
        report.append("")

        report.append(f"Number of Classes : {len(summary)}")

        report.append("")

        report.append("Classes :")

        for cls in summary.index:
            report.append(f"   • {cls}")

        report.append("")

        report.append(f"Training Images   : {total_train}")
        report.append(f"Validation Images : {total_val}")
        report.append(f"Testing Images    : {total_test}")
        report.append(f"Total Images      : {total_images}")

        report.append("")
        report.append("=" * 70)
        report.append("Images Per Class")
        report.append("=" * 70)

        report.append(summary.to_string())

        report.append("")
        report.append("=" * 70)
        report.append("Files Generated")
        report.append("=" * 70)

        report.append("- class_distribution.png")
        report.append("- image_resolution_distribution.png")
        report.append("- image_formats.png")
        report.append("- sample_images_train.png")
        report.append("- sample_images_validation.png")
        report.append("- sample_images_test.png")
        report.append("- dataset_summary.csv")
        report.append("- image_resolution.csv")
        report.append("- image_formats.csv")

        report_path = (
            DATASET_ANALYSIS_DIR /
            "dataset_report.txt"
        )

        with open(report_path, "w", encoding="utf-8") as file:
            file.write("\n".join(report))

        print("\nDataset report generated successfully.")

    # =====================================================
    # Run Complete Analysis
    # =====================================================

    def run_complete_analysis(self):

        print("=" * 70)
        print("RUNNING DATASET ANALYSIS")
        print("=" * 70)

        self.loader.validate_dataset()

        summary = self.generate_dataset_summary()

        self.image_analysis.plot_class_distribution()

        self.image_analysis.plot_resolution_distribution()

        self.image_analysis.plot_image_formats()

        self.image_analysis.save_sample_images()

        self.generate_dataset_report(summary)

        print("\nModule 1 Completed Successfully.")