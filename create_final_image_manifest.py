
from pathlib import Path

import pandas as pd


# --------------------------------------------------
# Configuration
# --------------------------------------------------

BASE = Path("results/dataset_analysis")

SOURCE_MANIFEST = BASE / "final_source_family_split_manifest.csv"

OUTPUT_MANIFEST = BASE / "final_image_manifest.csv"

SPLIT_OUTPUTS = {
    "train": BASE / "final_train_manifest.csv",
    "validation": BASE / "final_validation_manifest.csv",
    "test": BASE / "final_test_manifest.csv",
}

DATASET_ROOT = Path("dataset/original/data/data")

CLASS_NAMES = [
    "Coccidiosis",
    "Healthy",
    "New Castle Disease",
    "Salmonella",
]

CLASS_TO_INDEX = {
    name: index for index, name in enumerate(CLASS_NAMES)
}

VALID_SPLITS = {"train", "validation", "test"}

VALID_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


# --------------------------------------------------
# 1. Load source-family manifest
# --------------------------------------------------

print("Loading final source-family manifest...")

df = pd.read_csv(
    SOURCE_MANIFEST,
    dtype={
        "component_id": str,
        "class_name": str,
        "source_id": str,
        "original_path": str,
        "split": str,
    }
)

required_columns = {
    "component_id",
    "class_name",
    "source_id",
    "original_path",
    "split",
    "component_status",
}

if not required_columns.issubset(df.columns):
    raise ValueError("Source manifest is missing required columns.")

print("Source-family records:", len(df))


# --------------------------------------------------
# 2. Validate records
# --------------------------------------------------

if df[list(required_columns)].isna().any().any():
    raise ValueError("Missing values found in required columns.")

if df.duplicated(["class_name", "source_id"]).any():
    raise ValueError("Duplicate source-family records found.")

if df["original_path"].duplicated().any():
    raise ValueError("An original image path appears more than once.")

if not set(df["class_name"]).issubset(set(CLASS_NAMES)):
    raise ValueError("Unexpected class name found.")

if not set(df["split"]).issubset(VALID_SPLITS):
    raise ValueError("Unexpected split name found.")

if not df["component_status"].eq("SINGLE_CLASS").all():
    raise ValueError("Quarantined component found in final manifest.")

# A component must belong to exactly one class and one split.
component_check = df.groupby("component_id").agg(
    class_count=("class_name", "nunique"),
    split_count=("split", "nunique"),
)

if not component_check["class_count"].eq(1).all():
    raise ValueError("A component contains multiple classes.")

if not component_check["split_count"].eq(1).all():
    raise ValueError("A component crosses splits.")


# --------------------------------------------------
# 3. Validate original image paths
# --------------------------------------------------

print("\nValidating original image files...")

resolved_root = DATASET_ROOT.resolve()

resolved_paths = []
missing_paths = []
invalid_paths = []

for raw_path in df["original_path"]:

    path = Path(raw_path)

    if not path.is_absolute():
        path = Path.cwd() / path

    path = path.resolve()

    if not path.is_file():
        missing_paths.append(str(path))
        continue

    # Prevent paths outside the expected dataset.
    if not path.is_relative_to(resolved_root):
        invalid_paths.append(str(path))
        continue

    if path.suffix.lower() not in VALID_EXTENSIONS:
        invalid_paths.append(str(path))
        continue

    resolved_paths.append(str(path))

if missing_paths:
    raise FileNotFoundError(
        f"{len(missing_paths)} original images are missing. "
        f"First examples: {missing_paths[:5]}"
    )

if invalid_paths:
    raise ValueError(
        f"{len(invalid_paths)} paths are invalid. "
        f"First examples: {invalid_paths[:5]}"
    )

if len(resolved_paths) != len(df):
    raise RuntimeError("Path validation count mismatch.")

df["image_path"] = resolved_paths


# --------------------------------------------------
# 4. Validate class-folder correspondence
# --------------------------------------------------

print("Validating class-folder correspondence...")

for row in df.itertuples(index=False):

    actual_class_folder = Path(row.image_path).parent.name

    if actual_class_folder != row.class_name:
        raise ValueError(
            f"Class-folder mismatch: {row.image_path} "
            f"expected {row.class_name}, "
            f"found {actual_class_folder}"
        )


# --------------------------------------------------
# 5. Add class indices
# --------------------------------------------------

df["class_index"] = df["class_name"].map(CLASS_TO_INDEX)

if df["class_index"].isna().any():
    raise ValueError("Unable to map some classes to indices.")

df["class_index"] = df["class_index"].astype(int)


# --------------------------------------------------
# 6. Select final manifest columns
# --------------------------------------------------

manifest = df[
    [
        "image_path",
        "class_name",
        "class_index",
        "split",
        "component_id",
        "source_id",
    ]
].copy()

manifest = manifest.sort_values(
    ["split", "class_index", "source_id"]
).reset_index(drop=True)


# --------------------------------------------------
# 7. Save combined and individual manifests
# --------------------------------------------------

manifest.to_csv(OUTPUT_MANIFEST, index=False)

for split_name, output_path in SPLIT_OUTPUTS.items():

    split_df = manifest[
        manifest["split"] == split_name
    ].copy()

    split_df.to_csv(output_path, index=False)


# --------------------------------------------------
# 8. Final validation
# --------------------------------------------------

expected_counts = {
    "train": 5614,
    "validation": 1213,
    "test": 1202,
}

actual_counts = manifest["split"].value_counts().to_dict()

for split_name, expected in expected_counts.items():

    actual = actual_counts.get(split_name, 0)

    if actual != expected:
        raise RuntimeError(
            f"{split_name} count mismatch: "
            f"expected {expected}, got {actual}"
        )

if len(manifest) != 8029:
    raise RuntimeError("Total image count is not 8,029.")

if manifest["image_path"].duplicated().any():
    raise RuntimeError("Duplicate image paths found.")

print("\n========== FINAL IMAGE MANIFEST ==========")

print("Total original images:", len(manifest))

print("\nImages by split:")
print(
    manifest.groupby("split").size().to_string()
)

print("\nImages by split and class:")
print(
    manifest.groupby(["split", "class_name"])
    .size()
    .to_string()
)

print("\nUnique components:", manifest["component_id"].nunique())
print("Unique source families:", manifest["source_id"].nunique())
print("Missing paths:", len(missing_paths))
print("Invalid paths:", len(invalid_paths))

print("\nSaved files:")

print(OUTPUT_MANIFEST)

for path in SPLIT_OUTPUTS.values():
    print(path)

print("\nFinal image manifest generated successfully.")
