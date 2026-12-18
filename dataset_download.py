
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
import shutil
import sys


# =========================================================
# Configuration
# =========================================================

DATASET = "chandrashekarnatesh/poultry-diseases"

PROJECT_ROOT = Path(__file__).resolve().parent

DOWNLOAD_DIR = PROJECT_ROOT / "dataset" / "original"

# Expected extracted dataset structure
DATASET_ROOT = DOWNLOAD_DIR / "data" / "data"

TRAIN_DIR = DATASET_ROOT / "train"
VAL_DIR = DATASET_ROOT / "val"
TEST_DIR = DATASET_ROOT / "test"

EXPECTED_SPLITS = [
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
]

DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)


# =========================================================
# Helper Functions
# =========================================================

def find_kaggle_executable():
    """
    Find the Kaggle CLI executable.

    Checks the active environment first, then the project's
    virtual environment.
    """

    kaggle_executable = shutil.which("kaggle")

    if kaggle_executable:
        return kaggle_executable

    # Fallback: project virtual environment
    if sys.platform == "win32":
        candidate = PROJECT_ROOT / ".venv" / "Scripts" / "kaggle.exe"
    else:
        candidate = PROJECT_ROOT / ".venv" / "bin" / "kaggle"

    if candidate.exists():
        return str(candidate)

    raise FileNotFoundError(
        "Kaggle CLI was not found.\n"
        "Activate your virtual environment and install Kaggle:\n"
        "uv pip install --python .venv/bin/python kaggle"
    )


def dataset_already_extracted():
    """Check whether all expected dataset splits exist."""

    return all(path.is_dir() for path in EXPECTED_SPLITS)


def download_dataset():
    """Download the dataset from Kaggle if needed."""

    print("=" * 60)
    print("POULTRY DISEASE DATASET DOWNLOADER")
    print("=" * 60)

    # Avoid downloading again if the dataset is already extracted.
    if dataset_already_extracted():
        print("\nDataset is already extracted.")
        print(f"Location: {DATASET_ROOT}")
        return

    # Reuse an existing ZIP instead of downloading it again.
    existing_zip_files = list(DOWNLOAD_DIR.glob("*.zip"))

    if existing_zip_files:
        print("\nExisting ZIP archive found:")
        for zip_file in existing_zip_files:
            print(f"  - {zip_file.name}")
        print("\nSkipping download.")
        return

    try:
        kaggle_executable = find_kaggle_executable()

        command = [
            kaggle_executable,
            "datasets",
            "download",
            "-d",
            DATASET,
            "-p",
            str(DOWNLOAD_DIR),
        ]

        print(f"\nDataset: {DATASET}")
        print(f"Download location: {DOWNLOAD_DIR}")
        print("\nStarting download...\n")

        subprocess.run(command, check=True)

        print("\nDownload command completed.")

    except FileNotFoundError as error:
        print(f"\nERROR: {error}")
        sys.exit(1)

    except subprocess.CalledProcessError as error:
        print("\nKaggle download failed.")
        print("Check your internet connection and Kaggle credentials.")
        print(f"Exit code: {error.returncode}")
        sys.exit(1)


def validate_zip(zip_file):
    """
    Validate ZIP integrity and check extraction paths
    before extracting.
    """

    print(f"\nValidating archive: {zip_file.name}")

    try:
        with zipfile.ZipFile(zip_file, "r") as archive:

            # Check whether the archive is corrupted.
            corrupted_file = archive.testzip()

            if corrupted_file is not None:
                raise ValueError(
                    f"Corrupted file found inside ZIP: {corrupted_file}"
                )

            # Prevent path traversal during extraction.
            destination = DOWNLOAD_DIR.resolve()

            for member in archive.infolist():
                member_path = (DOWNLOAD_DIR / member.filename).resolve()

                if not member_path.is_relative_to(destination):
                    raise ValueError(
                        f"Unsafe ZIP path detected: {member.filename}"
                    )

        print("ZIP integrity check passed.")

    except zipfile.BadZipFile as error:
        raise ValueError(
            f"Invalid or incomplete ZIP archive: {zip_file.name}"
        ) from error


def extract_dataset():
    """Extract downloaded ZIP files safely."""

    zip_files = list(DOWNLOAD_DIR.glob("*.zip"))

    if not zip_files:
        if dataset_already_extracted():
            print("\nDataset is already extracted. No ZIP required.")
            return

        raise FileNotFoundError(
            "\nNo ZIP archive found and the dataset is not extracted."
        )

    for zip_file in zip_files:

        print("\n" + "=" * 60)
        print(f"EXTRACTING: {zip_file.name}")
        print("=" * 60)

        # Validate before extraction.
        validate_zip(zip_file)

        with zipfile.ZipFile(zip_file, "r") as archive:
            archive.extractall(DOWNLOAD_DIR)

        print("\nExtraction completed.")

    # Verify expected directory structure.
    verify_dataset_structure()

    print("\nOriginal ZIP archive(s) have been retained.")
    print("Delete them manually only after confirming the dataset.")


def verify_dataset_structure():
    """Verify train, validation and test directories."""

    print("\nChecking dataset directory structure...")

    missing_directories = []

    for directory in EXPECTED_SPLITS:

        if directory.is_dir():
            print(f"[OK] {directory}")
        else:
            print(f"[MISSING] {directory}")
            missing_directories.append(directory)

    if missing_directories:

        raise FileNotFoundError(
            "\nExpected dataset structure was not found.\n"
            "Check the archive's internal folder structure before "
            "changing the dataset paths in config.py."
        )

    print("\nAll three dataset splits were found successfully.")


def show_summary():
    """Display final dataset information."""

    print("\n" + "=" * 60)
    print("DATASET VERIFICATION SUMMARY")
    print("=" * 60)

    print(f"Dataset ID : {DATASET}")
    print(f"Location   : {DOWNLOAD_DIR.resolve()}")

    print("\nDataset splits:")

    for name, directory in [
        ("Train", TRAIN_DIR),
        ("Validation", VAL_DIR),
        ("Test", TEST_DIR),
    ]:
        print(f"{name:12}: {directory}")

    print("\nDataset is ready for the next verification step.")


# =========================================================
# Main
# =========================================================

if __name__ == "__main__":

    try:
        download_dataset()
        extract_dataset()
        verify_dataset_structure()
        show_summary()

    except (FileNotFoundError, ValueError, OSError) as error:
        print(f"\nERROR: {error}")
        sys.exit(1)
