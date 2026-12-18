
"""
=========================================================
Image Analysis
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models

Functions
---------
1. Class Distribution
2. Image Resolution Analysis
3. Image Format Analysis
4. Sample Image Visualization
5. Image Integrity Analysis

Features
--------
- Reproducible independent sampling
- Corrupt image detection
- Split-wise and class-wise integrity reports
- CSV and PNG output
=========================================================
"""

import random
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd

from config import (
    DATASET_ANALYSIS_DIR,
    IMAGE_EXTENSIONS,
    MAX_IMAGES_PER_CLASS,
    RANDOM_SEED,
)

from utils.dataset_loader import DatasetLoader


class ImageAnalysis:
    """Performs exploratory analysis of the poultry image dataset."""

    def __init__(self):
        self.loader = DatasetLoader()

        self.dataset = {
            "Train": self.loader.train_dir,
            "Validation": self.loader.val_dir,
            "Test": self.loader.test_dir,
        }

        self.class_names = self.loader.class_names.copy()

        self.image_extensions = {
            extension.lower() for extension in IMAGE_EXTENSIONS
        }

        DATASET_ANALYSIS_DIR.mkdir(
            parents=True,
            exist_ok=True,
        )

    # =====================================================
    # Internal Helpers
    # =====================================================

    def _validate_split(self, split_name, split_path):
        """Validate the expected class folders in a split."""

        if not split_path.is_dir():
            raise FileNotFoundError(
                f"{split_name} directory not found: {split_path}"
            )

        actual_classes = {
            folder.name
            for folder in split_path.iterdir()
            if folder.is_dir()
        }

        expected_classes = set(self.class_names)

        missing = expected_classes - actual_classes
        unexpected = actual_classes - expected_classes

        if missing or unexpected:
            raise ValueError(
                f"Invalid class folders in {split_name} split.\n"
                f"Missing: {sorted(missing)}\n"
                f"Unexpected: {sorted(unexpected)}"
            )

    def _get_images(self, class_dir):
        """Return supported image files in deterministic order."""

        return sorted(
            [
                path
                for path in class_dir.iterdir()
                if path.is_file()
                and path.suffix.lower() in self.image_extensions
            ],
            key=lambda path: path.name.lower(),
        )

    def _get_image_iterator(self):
        """Yield split name, class name and image path."""

        for split_name, split_path in self.dataset.items():

            self._validate_split(split_name, split_path)

            for class_name in self.class_names:

                class_dir = split_path / class_name

                for image_path in self._get_images(class_dir):
                    yield split_name, class_name, image_path

    def _save_dataframe(self, dataframe, filename):
        """Save a DataFrame as a CSV file."""

        output_path = DATASET_ANALYSIS_DIR / filename

        dataframe.to_csv(
            output_path,
            index=False,
        )

        print(f"Saved: {output_path}")

    def _sample_valid_images(
        self,
        images,
        sample_size,
        rng,
    ):
        """
        Select valid, decodable images reproducibly.

        If a sampled image is corrupt, remaining candidates
        are checked until the requested sample size is reached
        or no valid images remain.
        """

        if sample_size <= 0 or not images:
            return []

        candidates = list(images)
        rng.shuffle(candidates)

        selected = []

        for image_path in candidates:

            image = cv2.imread(str(image_path))

            if image is None:
                continue

            selected.append((image_path, image))

            if len(selected) >= sample_size:
                break

        return selected

    # =====================================================
    # Class Distribution
    # =====================================================

    def class_distribution(self):
        """Calculate image counts for every class and split."""

        train = self.loader.count_images(self.loader.train_dir)
        val = self.loader.count_images(self.loader.val_dir)
        test = self.loader.count_images(self.loader.test_dir)

        df = pd.DataFrame(
            {
                "Class": self.class_names,
                "Train": [train[name] for name in self.class_names],
                "Validation": [val[name] for name in self.class_names],
                "Test": [test[name] for name in self.class_names],
            }
        )

        df["Total"] = (
            df["Train"] + df["Validation"] + df["Test"]
        )

        self._save_dataframe(
            df,
            "class_distribution.csv",
        )

        return df

    # =====================================================
    # Plot Class Distribution
    # =====================================================

    def plot_class_distribution(self):
        """Plot image counts across dataset splits."""

        df = self.class_distribution()

        plot_df = df.set_index("Class")[
            ["Train", "Validation", "Test"]
        ]

        ax = plot_df.plot(
            kind="bar",
            figsize=(10, 6),
        )

        ax.set_title("Class Distribution Across Dataset Splits")
        ax.set_xlabel("Classes")
        ax.set_ylabel("Number of Images")

        plt.xticks(rotation=20)
        plt.tight_layout()

        output_path = (
            DATASET_ANALYSIS_DIR / "class_distribution.png"
        )

        plt.savefig(output_path, dpi=300)
        plt.close()

        print(f"Saved: {output_path}")

    # =====================================================
    # Image Resolution Analysis
    # =====================================================

    def image_resolution_analysis(self):
        """
        Analyze image dimensions.

        Samples at most MAX_IMAGES_PER_CLASS images per
        class per split. Sampling is reproducible.
        """

        if (
            not isinstance(MAX_IMAGES_PER_CLASS, int)
            or isinstance(MAX_IMAGES_PER_CLASS, bool)
            or MAX_IMAGES_PER_CLASS <= 0
        ):
            raise ValueError(
                "MAX_IMAGES_PER_CLASS must be a positive integer."
            )

        image_data = []
        corrupt_images = []

        rng = random.Random(RANDOM_SEED)

        print("\nAnalyzing Image Resolutions...\n")

        for split_name, split_path in self.dataset.items():

            self._validate_split(split_name, split_path)

            for class_name in self.class_names:

                class_dir = split_path / class_name
                images = self._get_images(class_dir)

                sample_size = min(
                    MAX_IMAGES_PER_CLASS,
                    len(images),
                )

                selected_images = self._sample_valid_images(
                    images,
                    sample_size,
                    rng,
                )

                selected_paths = {
                    path for path, _ in selected_images
                }

                for image_path, image in selected_images:

                    height, width = image.shape[:2]

                    image_data.append(
                        {
                            "Split": split_name,
                            "Class": class_name,
                            "Image_Path": str(image_path),
                            "Width": width,
                            "Height": height,
                        }
                    )

                # Record unreadable files encountered while
                # searching for valid samples.
                for image_path in images:

                    if image_path in selected_paths:
                        continue

                    # Only inspect files that might have been
                    # encountered before filling the sample.
                    # Full corruption detection is handled by
                    # image_integrity_analysis().
                    pass

        df = pd.DataFrame(
            image_data,
            columns=[
                "Split",
                "Class",
                "Image_Path",
                "Width",
                "Height",
            ],
        )

        self._save_dataframe(
            df,
            "image_resolution.csv",
        )

        print(f"Valid sampled images: {len(df)}")

        return df

    # =====================================================
    # Plot Resolution
    # =====================================================

    def plot_resolution_distribution(self):
        """Plot width and height distributions."""

        df = self.image_resolution_analysis()

        if df.empty:
            raise ValueError(
                "No valid images available for resolution analysis."
            )

        plt.figure(figsize=(10, 6))

        plt.hist(
            df["Width"],
            bins=30,
            alpha=0.7,
            label="Width",
        )

        plt.hist(
            df["Height"],
            bins=30,
            alpha=0.7,
            label="Height",
        )

        plt.xlabel("Pixels")
        plt.ylabel("Frequency")
        plt.title("Image Resolution Distribution")
        plt.legend()

        plt.tight_layout()

        output_path = (
            DATASET_ANALYSIS_DIR
            / "image_resolution_distribution.png"
        )

        plt.savefig(output_path, dpi=300)
        plt.close()

        print(f"Saved: {output_path}")

    # =====================================================
    # Image Format Analysis
    # =====================================================

    def image_format_analysis(self):
        """Count supported image formats across all splits."""

        formats = Counter()

        for _, _, image_path in self._get_image_iterator():
            formats[image_path.suffix.lower()] += 1

        df = pd.DataFrame(
            [
                {
                    "Format": image_format,
                    "Count": count,
                }
                for image_format, count in sorted(formats.items())
            ],
            columns=["Format", "Count"],
        )

        self._save_dataframe(
            df,
            "image_formats.csv",
        )

        return df

    # =====================================================
    # Plot Image Formats
    # =====================================================

    def plot_image_formats(self):
        """Plot supported image format distribution."""

        df = self.image_format_analysis()

        if df.empty:
            raise ValueError(
                "No supported images found for format analysis."
            )

        plt.figure(figsize=(7, 7))

        plt.pie(
            df["Count"],
            labels=df["Format"],
            autopct="%1.1f%%",
            startangle=90,
        )

        plt.title("Image Format Distribution")
        plt.tight_layout()

        output_path = (
            DATASET_ANALYSIS_DIR / "image_formats.png"
        )

        plt.savefig(output_path, dpi=300)
        plt.close()

        print(f"Saved: {output_path}")

    # =====================================================
    # Image Integrity Analysis
    # =====================================================

    def image_integrity_analysis(self):
        """
        Check every supported image for successful decoding.

        Reports valid and corrupt counts overall,
        by split, and by class.
        """

        print("\nChecking Image Integrity...\n")

        valid_count = 0
        corrupt_images = []

        summary = []

        for split_name, class_name, image_path in (
            self._get_image_iterator()
        ):

            image = cv2.imread(str(image_path))

            if image is None:

                corrupt_images.append(
                    {
                        "Split": split_name,
                        "Class": class_name,
                        "Image_Path": str(image_path),
                    }
                )

            else:
                valid_count += 1

        corrupt_df = pd.DataFrame(
            corrupt_images,
            columns=[
                "Split",
                "Class",
                "Image_Path",
            ],
        )

        # Calculate totals for every split and class.
        for split_name in self.dataset:

            for class_name in self.class_names:

                split_class_corrupt = (
                    corrupt_df[
                        (corrupt_df["Split"] == split_name)
                        & (corrupt_df["Class"] == class_name)
                    ]
                )

                class_dir = (
                    self.dataset[split_name] / class_name
                )

                total_files = len(self._get_images(class_dir))
                corrupt_count = len(split_class_corrupt)

                summary.append(
                    {
                        "Split": split_name,
                        "Class": class_name,
                        "Total_Files": total_files,
                        "Valid_Images": total_files - corrupt_count,
                        "Corrupt_Images": corrupt_count,
                    }
                )

        summary_df = pd.DataFrame(summary)

        self._save_dataframe(
            corrupt_df,
            "corrupt_images.csv",
        )

        self._save_dataframe(
            summary_df,
            "image_integrity_summary.csv",
        )

        total_files = valid_count + len(corrupt_df)

        print("=" * 60)
        print("IMAGE INTEGRITY REPORT")
        print("=" * 60)
        print(f"Total files scanned: {total_files}")
        print(f"Valid images: {valid_count}")
        print(f"Corrupt images: {len(corrupt_df)}")
        print("=" * 60)

        return {
            "total_files": total_files,
            "valid_images": valid_count,
            "corrupt_images": len(corrupt_df),
            "corrupt_image_paths": corrupt_df,
            "summary": summary_df,
        }

    # =====================================================
    # Sample Images
    # =====================================================

    def save_sample_images(self, samples_per_class=5):
        """
        Save reproducible sample-image grids for each split.

        Invalid images are skipped and replaced by other
        valid candidates when available.
        """

        if (
            not isinstance(samples_per_class, int)
            or isinstance(samples_per_class, bool)
            or samples_per_class <= 0
        ):
            raise ValueError(
                "samples_per_class must be a positive integer."
            )

        for split_index, (split_name, split_path) in enumerate(
            self.dataset.items()
        ):

            self._validate_split(split_name, split_path)

            rng = random.Random(
                RANDOM_SEED + split_index
            )

            fig, axes = plt.subplots(
                nrows=len(self.class_names),
                ncols=samples_per_class,
                figsize=(
                    3 * samples_per_class,
                    3 * len(self.class_names),
                ),
                squeeze=False,
            )

            fig.suptitle(
                f"{split_name} Dataset Samples",
                fontsize=16,
            )

            for row, class_name in enumerate(self.class_names):

                class_folder = split_path / class_name
                images = self._get_images(class_folder)

                selected_images = self._sample_valid_images(
                    images,
                    min(samples_per_class, len(images)),
                    rng,
                )

                axes[row, 0].set_ylabel(
                    class_name,
                    fontsize=10,
                )

                for col, (image_path, image) in enumerate(
                    selected_images
                ):

                    image = cv2.cvtColor(
                        image,
                        cv2.COLOR_BGR2RGB,
                    )

                    axes[row, col].imshow(image)
                    axes[row, col].set_title(
                        image_path.name,
                        fontsize=8,
                    )
                    axes[row, col].axis("off")

                if not selected_images:
                    axes[row, 0].text(
                        0.5,
                        0.5,
                        "No valid images",
                        ha="center",
                        va="center",
                    )

                for col in range(
                    len(selected_images),
                    samples_per_class,
                ):
                    axes[row, col].axis("off")

            plt.tight_layout(rect=[0, 0, 1, 0.96])

            output_path = (
                DATASET_ANALYSIS_DIR
                / f"sample_images_{split_name.lower()}.png"
            )

            plt.savefig(output_path, dpi=300)
            plt.close(fig)

            print(f"Saved: {output_path}")
