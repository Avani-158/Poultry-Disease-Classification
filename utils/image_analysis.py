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
=========================================================
"""

import random
from collections import Counter
from unittest import loader

import cv2
import matplotlib.pyplot as plt
import pandas as pd

from config import (
    DATASET_ANALYSIS_DIR,
    IMAGE_EXTENSIONS,
    MAX_IMAGES_PER_CLASS
)

from utils.dataset_loader import DatasetLoader


class ImageAnalysis:

    def __init__(self):

        self.loader = DatasetLoader()

        self.dataset = {
            "Train": self.loader.train_dir,
            "Validation": self.loader.val_dir,
            "Test": self.loader.test_dir
        }

    # =====================================================
    # Class Distribution
    # =====================================================

    def class_distribution(self):

        train = self.loader.count_images(self.loader.train_dir)
        val = self.loader.count_images(self.loader.val_dir)
        test = self.loader.count_images(self.loader.test_dir)

        df = pd.DataFrame({
            "Train": train,
            "Validation": val,
            "Test": test
        })

        df.to_csv(
            DATASET_ANALYSIS_DIR / "class_distribution.csv"
        )

        return df

    # =====================================================
    # Plot Class Distribution
    # =====================================================

    def plot_class_distribution(self):

        df = self.class_distribution()

        ax = df.plot(
            kind="bar",
            figsize=(10,6)
        )

        ax.set_title("Class Distribution")

        ax.set_xlabel("Classes")

        ax.set_ylabel("Number of Images")

        plt.xticks(rotation=20)

        plt.tight_layout()

        plt.savefig(
            DATASET_ANALYSIS_DIR /
            "class_distribution.png",
            dpi=300
        )

        plt.close()

    # =====================================================
    # Image Resolution Analysis
    # =====================================================

    def image_resolution_analysis(self):

        image_data = []

        print("\nAnalyzing Image Resolutions...\n")

        for split_name, split_path in self.dataset.items():

            for class_dir in split_path.iterdir():

                if not class_dir.is_dir():
                    continue

                images = [
                    img for img in class_dir.iterdir()
                    if img.suffix.lower() in IMAGE_EXTENSIONS
                ]

                sample_size = min(
                    MAX_IMAGES_PER_CLASS,
                    len(images)
                )

                images = random.sample(images, sample_size)

                for image_path in images:

                    image = cv2.imread(str(image_path))

                    if image is None:
                        continue

                    h, w = image.shape[:2]

                    image_data.append({
                        "Split": split_name,
                        "Class": class_dir.name,
                        "Width": w,
                        "Height": h
                    })

        df = pd.DataFrame(image_data)

        df.to_csv(
            DATASET_ANALYSIS_DIR /
            "image_resolution.csv",
            index=False
        )

        return df

    # =====================================================
    # Plot Resolution
    # =====================================================

    def plot_resolution_distribution(self):

        df = self.image_resolution_analysis()

        plt.figure(figsize=(10,6))

        plt.hist(
            df["Width"],
            bins=30,
            alpha=0.7,
            label="Width"
        )

        plt.hist(
            df["Height"],
            bins=30,
            alpha=0.7,
            label="Height"
        )

        plt.xlabel("Pixels")

        plt.ylabel("Frequency")

        plt.title("Image Resolution Distribution")

        plt.legend()

        plt.tight_layout()

        plt.savefig(
            DATASET_ANALYSIS_DIR /
            "image_resolution_distribution.png",
            dpi=300
        )

        plt.close()

    # =====================================================
    # Image Format Analysis
    # =====================================================

    def image_format_analysis(self):

        formats = []

        for split in self.dataset.values():

            for class_dir in split.iterdir():

                if not class_dir.is_dir():
                    continue

                for image in class_dir.iterdir():

                    formats.append(
                        image.suffix.lower()
                    )

        counter = Counter(formats)

        df = pd.DataFrame({

            "Format": counter.keys(),

            "Count": counter.values()

        })

        df.to_csv(

            DATASET_ANALYSIS_DIR /

            "image_formats.csv",

            index=False

        )

        return df

    # =====================================================
    # Plot Image Formats
    # =====================================================

    def plot_image_formats(self):

        df = self.image_format_analysis()

        plt.figure(figsize=(6,6))

        plt.pie(

            df["Count"],

            labels=df["Format"],

            autopct="%1.1f%%"

        )

        plt.title("Image Format Distribution")

        plt.savefig(

            DATASET_ANALYSIS_DIR /

            "image_formats.png",

            dpi=300

        )

        plt.close()

    # =====================================================
    # Sample Images
    # =====================================================

    def save_sample_images(self, samples_per_class=5):

        for split_name, split_path in self.dataset.items():

            classes = self.loader.get_classes()

            fig, axes = plt.subplots(
                len(classes),
                samples_per_class,
                figsize=(15,12)
            )

            fig.suptitle(
                f"{split_name} Dataset Samples",
                fontsize=16
            )

            for row, class_name in enumerate(classes):

                class_folder = split_path / class_name

                images = [
                    img for img in class_folder.iterdir()
                    if img.suffix.lower() in IMAGE_EXTENSIONS
                ]

                images = random.sample(
                    images,
                    min(samples_per_class, len(images))
                )

                for col, image_path in enumerate(images):

                    image = cv2.imread(str(image_path))

                    image = cv2.cvtColor(
                        image,
                        cv2.COLOR_BGR2RGB
                    )

                    axes[row, col].imshow(image)

                    axes[row, col].axis("off")

                    if col == 0:
                        axes[row, col].set_ylabel(
                            class_name,
                            fontsize=10
                        )

            plt.tight_layout()

            plt.savefig(

                DATASET_ANALYSIS_DIR /

                f"sample_images_{split_name.lower()}.png",

                dpi=300

            )

            plt.close()