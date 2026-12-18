
from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# CONFIGURATION
# ==================================================

BASE = Path("results/dataset_analysis")

COMPONENT_FILE = BASE / "source_group_component_manifest.csv"
AUDIT_FILE = BASE / "duplicate_component_audit.csv"
HASH_FILE = BASE / "exact_duplicate_images.csv"

OUTPUT_COMPONENTS = BASE / "final_component_split_manifest.csv"
OUTPUT_FAMILIES = BASE / "final_source_family_split_manifest.csv"
OUTPUT_SUMMARY = BASE / "final_split_summary.csv"
OUTPUT_QUARANTINE = BASE / "quarantined_component_manifest.csv"

SEED = 42

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

SPLIT_NAMES = ["train", "validation", "test"]


# ==================================================
# 1. LOAD AND VALIDATE INPUTS
# ==================================================

print("Loading audit files...")

component_df = pd.read_csv(
    COMPONENT_FILE,
    dtype={
        "component_id": str,
        "class_name": str,
        "source_id": str,
    }
)

audit_df = pd.read_csv(
    AUDIT_FILE,
    dtype={"component_id": str}
)

hash_df = pd.read_csv(
    HASH_FILE,
    dtype={
        "sha256": str,
        "class_name": str,
        "source_id": str,
    }
)

required_component_columns = {
    "component_id",
    "class_name",
    "source_id",
    "original_path",
    "file_count",
    "component_status",
}

required_audit_columns = {
    "component_id",
    "source_family_count",
    "class_count",
    "classes",
    "file_count",
    "status",
}

required_hash_columns = {
    "sha256",
    "class_name",
    "source_id",
}

if not required_component_columns.issubset(component_df.columns):
    raise ValueError("Component manifest is missing required columns.")

if not required_audit_columns.issubset(audit_df.columns):
    raise ValueError("Component audit is missing required columns.")

if not required_hash_columns.issubset(hash_df.columns):
    raise ValueError("Hash file is missing required columns.")

if component_df.duplicated(
    ["class_name", "source_id"]
).any():
    raise ValueError("Duplicate source-family entries found.")

if component_df["component_id"].isna().any():
    raise ValueError("Missing component IDs.")

if audit_df["component_id"].duplicated().any():
    raise ValueError("Duplicate component IDs in audit.")

if not set(component_df["component_id"]).issubset(
    set(audit_df["component_id"])
):
    raise ValueError("Component manifest and audit do not match.")

print("Source-family records:", len(component_df))
print("Connected components:", component_df["component_id"].nunique())


# ==================================================
# 2. SEPARATE ELIGIBLE AND QUARANTINED COMPONENTS
# ==================================================

eligible_audit = audit_df[
    audit_df["status"] == "SINGLE_CLASS"
].copy()

quarantine_audit = audit_df[
    audit_df["status"] == "LABEL_CONFLICT_QUARANTINE"
].copy()

eligible_ids = set(eligible_audit["component_id"])
quarantine_ids = set(quarantine_audit["component_id"])

if eligible_ids & quarantine_ids:
    raise ValueError("Eligible and quarantined component IDs overlap.")

eligible = component_df[
    component_df["component_id"].isin(eligible_ids)
].copy()

quarantined = component_df[
    component_df["component_id"].isin(quarantine_ids)
].copy()

if eligible.empty:
    raise ValueError("No eligible components found.")

if eligible["component_status"].ne("SINGLE_CLASS").any():
    raise ValueError("Unexpected status in eligible components.")

if quarantined["component_status"].ne(
    "LABEL_CONFLICT_QUARANTINE"
).any():
    raise ValueError("Unexpected status in quarantined components.")


# Every eligible component must contain exactly one class.
class_counts = eligible.groupby("component_id")[
    "class_name"
].nunique()

if not class_counts.eq(1).all():
    raise ValueError("An eligible component contains multiple classes.")

# Confirm component audit class agrees with family manifest.
audit_class_map = (
    eligible_audit.set_index("component_id")["classes"].to_dict()
)

for component_id, group in eligible.groupby("component_id"):
    actual_class = group["class_name"].iloc[0]

    if audit_class_map[component_id] != actual_class:
        raise ValueError(
            f"Class mismatch for component {component_id}"
        )

print("\nEligible components:", len(eligible_ids))
print("Quarantined components:", len(quarantine_ids))


# ==================================================
# 3. STRATIFIED COMPONENT-LEVEL SPLITTING
# ==================================================

rng = np.random.default_rng(SEED)

component_classes = (
    eligible[["component_id", "class_name"]]
    .drop_duplicates()
)

if component_classes["component_id"].duplicated().any():
    raise ValueError("A component has more than one class.")

split_assignments = {}

print("\nGenerating stratified component splits...")

for class_name in sorted(component_classes["class_name"].unique()):

    class_components = component_classes.loc[
        component_classes["class_name"] == class_name,
        "component_id"
    ].to_numpy()

    shuffled = rng.permutation(class_components)

    total = len(shuffled)

    n_train = int(round(total * TRAIN_RATIO))
    n_val = int(round(total * VAL_RATIO))
    n_test = total - n_train - n_val

    if min(n_train, n_val, n_test) < 1:
        raise ValueError(
            f"Insufficient components for class {class_name}"
        )

    train_ids = shuffled[:n_train]
    val_ids = shuffled[n_train:n_train + n_val]
    test_ids = shuffled[n_train + n_val:]

    for component_id in train_ids:
        split_assignments[component_id] = "train"

    for component_id in val_ids:
        split_assignments[component_id] = "validation"

    for component_id in test_ids:
        split_assignments[component_id] = "test"

    print(
        f"{class_name}: total={total}, "
        f"train={n_train}, val={n_val}, test={n_test}"
    )


# ==================================================
# 4. ASSIGN SPLITS TO COMPONENTS AND FAMILIES
# ==================================================

component_split_df = component_classes.copy()

component_split_df["split"] = (
    component_split_df["component_id"].map(split_assignments)
)

if component_split_df["split"].isna().any():
    raise ValueError("Some components have no split assignment.")

if component_split_df["component_id"].duplicated().any():
    raise ValueError("Duplicate component assignments.")

family_split_df = eligible.merge(
    component_split_df[["component_id", "split"]],
    on="component_id",
    how="left",
    validate="many_to_one"
)

if family_split_df["split"].isna().any():
    raise ValueError("Some source families have no split assignment.")

if family_split_df.duplicated(
    ["class_name", "source_id"]
).any():
    raise ValueError("Duplicate source-family assignments.")

# Every component must map to exactly one split.
component_split_counts = family_split_df.groupby(
    "component_id"
)["split"].nunique()

if not component_split_counts.eq(1).all():
    raise ValueError("A component crosses final splits.")


# ==================================================
# 5. VERIFY EXACT-HASH LEAKAGE
# ==================================================

print("\nChecking exact-hash leakage...")

family_split_lookup = family_split_df.set_index(
    ["class_name", "source_id"]
)["split"].to_dict()

eligible_hashes = hash_df.copy()

eligible_hashes["split"] = [
    family_split_lookup.get((row.class_name, row.source_id))
    for row in eligible_hashes.itertuples(index=False)
]

eligible_hashes = eligible_hashes.dropna(subset=["split"])

hash_split_counts = eligible_hashes.groupby(
    "sha256"
)["split"].nunique()

cross_split_hashes = hash_split_counts[
    hash_split_counts > 1
]

if not cross_split_hashes.empty:
    raise RuntimeError(
        f"Exact duplicate leakage detected: "
        f"{len(cross_split_hashes)} hashes cross splits."
    )

print("Exact duplicate hashes crossing splits: 0")


# ==================================================
# 6. CREATE QUARANTINE REPORT
# ==================================================

quarantine_output = quarantined.merge(
    quarantine_audit[
        [
            "component_id",
            "source_family_count",
            "classes",
            "file_count",
        ]
    ],
    on="component_id",
    how="left",
    validate="many_to_one"
)

quarantine_output.to_csv(OUTPUT_QUARANTINE, index=False)


# ==================================================
# 7. CREATE SPLIT SUMMARY
# ==================================================

summary = (
    family_split_df.groupby(
        ["split", "class_name"]
    )
    .agg(
        source_families=("source_id", "nunique"),
        components=("component_id", "nunique"),
        files_in_source_families=("file_count", "sum"),
    )
    .reset_index()
)

summary.to_csv(OUTPUT_SUMMARY, index=False)


# ==================================================
# 8. SAVE FINAL MANIFESTS
# ==================================================

component_split_df.to_csv(
    OUTPUT_COMPONENTS,
    index=False
)

family_split_df.to_csv(
    OUTPUT_FAMILIES,
    index=False
)


# ==================================================
# 9. FINAL VALIDATION
# ==================================================

assert len(component_split_df) == len(eligible_ids)

assert len(family_split_df) == len(eligible)

assert family_split_df["split"].isin(SPLIT_NAMES).all()

assert set(family_split_df["component_id"]) == eligible_ids

assert not family_split_df.duplicated(
    ["class_name", "source_id"]
).any()

print("\n========== FINAL SPLIT SUMMARY ==========")
print(summary.to_string(index=False))

print("\nComponent counts by split:")
print(
    component_split_df["split"]
    .value_counts()
    .reindex(SPLIT_NAMES, fill_value=0)
    .to_string()
)

print("\nSource-family counts by split:")
print(
    family_split_df["split"]
    .value_counts()
    .reindex(SPLIT_NAMES, fill_value=0)
    .to_string()
)

print("\nQuarantined components:", len(quarantine_ids))
print("Exact duplicate leakage: 0")

print("\nSaved files:")
print(OUTPUT_COMPONENTS)
print(OUTPUT_FAMILIES)
print(OUTPUT_SUMMARY)
print(OUTPUT_QUARANTINE)

print("\nFinal component-level split generation completed.")
