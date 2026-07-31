"""
=========================================================
Poultry Disease Dataset Downloader
Author : Avani
Project: Comparative Analysis of Deep Learning Models
=========================================================
"""

from pathlib import Path
import subprocess
import zipfile
import os
import sys


# =========================================================
# Configuration
# =========================================================

DATASET = "chandrashekarnatesh/poultry-diseases"

PROJECT_ROOT = Path(__file__).parent

DOWNLOAD_DIR = PROJECT_ROOT / "dataset" / "original"

DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# Helper Functions
# =========================================================

def download_dataset():
    """Download dataset from Kaggle."""

    print("=" * 60)
    print("Downloading Poultry Disease Dataset")
    print("=" * 60)

    try:
        subprocess.run(
            [
                "kaggle",
                "datasets",
                "download",
                "-d",
                DATASET,
                "-p",
                str(DOWNLOAD_DIR),
            ],
            check=True,
        )

        print("\nDownload completed successfully!")

    except subprocess.CalledProcessError:
        print("\nDownload failed!")
        print("Check your Kaggle installation or kaggle.json credentials.")
        sys.exit()


def extract_dataset():
    """Extract downloaded zip files."""

    zip_files = list(DOWNLOAD_DIR.glob("*.zip"))

    if not zip_files:
        print("\nNo ZIP file found.")
        return

    for zip_file in zip_files:

        print(f"\nExtracting {zip_file.name}...")

        with zipfile.ZipFile(zip_file, "r") as zip_ref:
            zip_ref.extractall(DOWNLOAD_DIR)

        print("Extraction completed.")

        # Delete ZIP after extraction
        os.remove(zip_file)

        print("ZIP file removed.")


def show_summary():
    print("\n" + "=" * 60)
    print("Dataset Ready!")
    print("=" * 60)

    print(f"Location : {DOWNLOAD_DIR.resolve()}")


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":

    download_dataset()

    extract_dataset()

    show_summary()