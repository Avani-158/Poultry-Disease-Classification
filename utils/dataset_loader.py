"""
=========================================================
Dataset Loader
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models
Dataset : Poultry Disease Classification

Responsibilities:
✔ Validate dataset structure
✔ Discover dataset classes
✔ Count images
✔ Collect image paths
✔ Display dataset statistics
=========================================================
"""

from pathlib import Path
import pandas as pd

from config import (
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
    IMAGE_EXTENSIONS
)


class DatasetLoader:

    def __init__(self):
        self.train_dir = TRAIN_DIR
        self.val_dir = VAL_DIR
        self.test_dir = TEST_DIR

    # =====================================================
    # Validate Dataset Structure
    # =====================================================

    def validate_dataset(self):

        print("=" * 60)
        print("VALIDATING DATASET")
        print("=" * 60)

        required_dirs = [
            self.train_dir,
            self.val_dir,
            self.test_dir
        ]

        for directory in required_dirs:

            if not directory.exists():
                raise FileNotFoundError(
                    f"\nDirectory not found:\n{directory}"
                )

        print("Dataset structure verified successfully.\n")

    # =====================================================
    # Get Class Names
    # =====================================================

    def get_classes(self):

        classes = sorted([
            folder.name
            for folder in self.train_dir.iterdir()
            if folder.is_dir()
        ])

        return classes

    # =====================================================
    # Count Images in One Split
    # =====================================================

    def count_images(self, split_dir: Path):

        counts = {}

        for class_name in self.get_classes():

            class_folder = split_dir / class_name

            total = len([
                img
                for img in class_folder.iterdir()
                if img.suffix.lower() in IMAGE_EXTENSIONS
            ])

            counts[class_name] = total

        return counts

    # =====================================================
    # Get Image Paths
    # =====================================================

    def get_image_paths(self, split_dir: Path):

        image_paths = []
        labels = []

        for class_name in self.get_classes():

            class_folder = split_dir / class_name

            for image_path in class_folder.iterdir():

                if image_path.suffix.lower() in IMAGE_EXTENSIONS:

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

        train_counts = self.count_images(self.train_dir)
        val_counts = self.count_images(self.val_dir)
        test_counts = self.count_images(self.test_dir)

        df = pd.DataFrame({
            "Train": train_counts,
            "Validation": val_counts,
            "Test": test_counts
        })

        df["Total"] = (
            df["Train"] +
            df["Validation"] +
            df["Test"]
        )

        print("\n")
        print("=" * 70)
        print("DATASET SUMMARY")
        print("=" * 70)

        print(df)

        print("=" * 70)

        print(f"Total Images : {df['Total'].sum()}")

        return df