
"""
=========================================================
Dataset Loader
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models
Dataset : Poultry Disease Classification

Responsibilities:
- Validate dataset structure and class consistency
- Use a fixed class-to-label mapping
- Count images in each dataset split
- Collect image paths and corresponding labels
- Generate dataset statistics
=========================================================
"""

from pathlib import Path

import pandas as pd

from config import (
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
    IMAGE_EXTENSIONS,
    CLASS_NAMES,
)


class DatasetLoader:
    """Loads and validates the poultry disease dataset structure."""

    def __init__(self):
        self.train_dir = Path(TRAIN_DIR)
        self.val_dir = Path(VAL_DIR)
        self.test_dir = Path(TEST_DIR)

        self.split_directories = {
            "Train": self.train_dir,
            "Validation": self.val_dir,
            "Test": self.test_dir,
        }

        self.class_names = list(CLASS_NAMES)
        self.image_extensions = {
            extension.lower() for extension in IMAGE_EXTENSIONS
        }

        if not self.class_names:
            raise ValueError("CLASS_NAMES cannot be empty.")

        if len(self.class_names) != len(set(self.class_names)):
            raise ValueError("CLASS_NAMES contains duplicate entries.")

    # =====================================================
    # Internal Helpers
    # =====================================================

    def _get_class_directory(self, split_dir: Path, class_name: str):
        """Return a validated class directory."""

        split_dir = Path(split_dir)

        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset split directory not found: {split_dir}"
            )

        class_dir = split_dir / class_name

        if not class_dir.is_dir():
            raise FileNotFoundError(
                f"Class directory not found: {class_dir}"
            )

        return class_dir

    def _get_images(self, class_dir: Path):
        """Return supported image files in deterministic order."""

        return sorted(
            (
                path
                for path in class_dir.iterdir()
                if path.is_file()
                and path.suffix.lower() in self.image_extensions
            ),
            key=lambda path: path.name.lower(),
        )

    def _validate_split_classes(self, split_dir: Path):
        """Check that a split contains exactly the expected class folders."""

        split_dir = Path(split_dir)

        if not split_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset split directory not found: {split_dir}"
            )

        actual_classes = {
            folder.name
            for folder in split_dir.iterdir()
            if folder.is_dir()
        }

        expected_classes = set(self.class_names)

        missing_classes = expected_classes - actual_classes
        unexpected_classes = actual_classes - expected_classes

        if missing_classes or unexpected_classes:
            raise ValueError(
                f"Invalid class folders in {split_dir}.\n"
                f"Missing classes: {sorted(missing_classes)}\n"
                f"Unexpected classes: {sorted(unexpected_classes)}"
            )

    # =====================================================
    # Validate Dataset Structure
    # =====================================================

    def validate_dataset(self):
        """Validate all dataset splits and ensure every class has images."""

        print("=" * 60)
        print("VALIDATING DATASET")
        print("=" * 60)

        for split_name, split_dir in self.split_directories.items():

            self._validate_split_classes(split_dir)

            for class_name in self.class_names:
                class_dir = self._get_class_directory(
                    split_dir, class_name
                )

                images = self._get_images(class_dir)

                if not images:
                    raise ValueError(
                        f"No supported images found for class "
                        f"'{class_name}' in {split_name} split:\n"
                        f"{class_dir}"
                    )

        print("Dataset structure verified successfully.")
        print(f"Classes: {self.class_names}")
        print("All splits contain images for every expected class.\n")

        return True

    # =====================================================
    # Get Class Names
    # =====================================================

    def get_classes(self):
        """
        Return classes in the fixed configuration order.

        This order must remain consistent across all experiments.
        """

        self._validate_split_classes(self.train_dir)

        return self.class_names.copy()

    # =====================================================
    # Count Images in One Split
    # =====================================================

    def count_images(self, split_dir: Path):
        """Count supported image files for each configured class."""

        split_dir = Path(split_dir)

        self._validate_split_classes(split_dir)

        counts = {}

        for class_name in self.class_names:

            class_dir = self._get_class_directory(
                split_dir, class_name
            )

            counts[class_name] = len(self._get_images(class_dir))

        return counts

    # =====================================================
    # Get Image Paths
    # =====================================================

    def get_image_paths(self, split_dir: Path):
        """Return deterministically ordered image paths and class labels."""

        split_dir = Path(split_dir)

        self._validate_split_classes(split_dir)

        image_paths = []
        labels = []

        for class_name in self.class_names:

            class_dir = self._get_class_directory(
                split_dir, class_name
            )

            for image_path in self._get_images(class_dir):
                image_paths.append(image_path)
                labels.append(class_name)

        return image_paths, labels

    # =====================================================
    # Convenience Functions
    # =====================================================

    def get_train_data(self):
        return self.get_image_paths(self.train_dir)

    def get_validation_data(self):
        return self.get_image_paths(self.val_dir)

    def get_test_data(self):
        return self.get_image_paths(self.test_dir)

    # =====================================================
    # Dataset Summary
    # =====================================================

    def dataset_summary(self):
        """Generate image counts and totals for all dataset splits."""

        train_counts = self.count_images(self.train_dir)
        val_counts = self.count_images(self.val_dir)
        test_counts = self.count_images(self.test_dir)

        df = pd.DataFrame(
            {
                "Train": train_counts,
                "Validation": val_counts,
                "Test": test_counts,
            },
            index=self.class_names,
        )

        df["Total"] = (
            df["Train"] + df["Validation"] + df["Test"]
        )

        print("\n")
        print("=" * 70)
        print("DATASET SUMMARY")
        print("=" * 70)

        print(df.to_string())

        print("=" * 70)
        print(f"Total Images: {int(df['Total'].sum())}")
        print("=" * 70)

        return df
