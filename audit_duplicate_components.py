
from pathlib import Path
from collections import defaultdict

import pandas as pd


BASE = Path("results/dataset_analysis")

HASH_FILE = BASE / "exact_duplicate_images.csv"
SOURCE_FILE = BASE / "source_group_split_manifest.csv"

COMPONENT_FILE = BASE / "source_group_component_manifest.csv"
AUDIT_FILE = BASE / "duplicate_component_audit.csv"


# --------------------------------------------------
# 1. Load and validate inputs
# --------------------------------------------------

hash_df = pd.read_csv(HASH_FILE, dtype={
    "sha256": str,
    "class_name": str,
    "source_id": str,
})

source_df = pd.read_csv(SOURCE_FILE, dtype={
    "class_name": str,
    "source_id": str,
    "original_path": str,
})

required_hash = {
    "sha256", "class_name", "source_id",
    "path", "proposed_split"
}

required_source = {
    "class_name", "source_id", "original_path",
    "file_count", "split"
}

if not required_hash.issubset(hash_df.columns):
    raise ValueError("Hash CSV is missing required columns.")

if not required_source.issubset(source_df.columns):
    raise ValueError("Source manifest is missing required columns.")

if source_df.duplicated(["class_name", "source_id"]).any():
    raise ValueError("Duplicate source-family entries found.")

if hash_df[["sha256", "class_name", "source_id"]].isna().any().any():
    raise ValueError("Missing hash or source-family identifiers.")

print("Source families:", len(source_df))
print("Duplicate-file records:", len(hash_df))


# --------------------------------------------------
# 2. Create union-find structure
# --------------------------------------------------

nodes = list(
    zip(source_df["class_name"], source_df["source_id"])
)

parent = {node: node for node in nodes}
rank = {node: 0 for node in nodes}


def find(node):
    if parent[node] != node:
        parent[node] = find(parent[node])
    return parent[node]


def union(a, b):
    root_a = find(a)
    root_b = find(b)

    if root_a == root_b:
        return

    if rank[root_a] < rank[root_b]:
        root_a, root_b = root_b, root_a

    parent[root_b] = root_a

    if rank[root_a] == rank[root_b]:
        rank[root_a] += 1


# --------------------------------------------------
# 3. Build hash-to-source-family mapping ONCE
# --------------------------------------------------

hash_to_nodes = defaultdict(set)

for row in hash_df[
    ["sha256", "class_name", "source_id"]
].itertuples(index=False):

    digest, class_name, source_id = row
    node = (class_name, source_id)

    if node not in parent:
        raise ValueError(f"Unknown source family: {node}")

    hash_to_nodes[digest].add(node)


# --------------------------------------------------
# 4. Connect source families sharing exact hashes
# --------------------------------------------------

connected_hash_count = 0

for digest, related_nodes in hash_to_nodes.items():

    if len(related_nodes) > 1:
        connected_hash_count += 1

        related_nodes = list(related_nodes)
        first = related_nodes[0]

        for other in related_nodes[1:]:
            union(first, other)


# --------------------------------------------------
# 5. Collect connected components
# --------------------------------------------------

components = defaultdict(list)

for node in nodes:
    components[find(node)].append(node)

print("\nConnected components:", len(components))
print(
    "Hashes connecting multiple source families:",
    connected_hash_count
)


# --------------------------------------------------
# 6. Build component-to-hash mapping ONCE
# --------------------------------------------------

root_to_hashes = defaultdict(set)

for digest, related_nodes in hash_to_nodes.items():

    # All nodes sharing a hash must belong to one component.
    component_roots = {
        find(node) for node in related_nodes
    }

    if len(component_roots) != 1:
        raise RuntimeError(
            f"Hash {digest} connects multiple unresolved components."
        )

    root = next(iter(component_roots))
    root_to_hashes[root].add(digest)


# --------------------------------------------------
# 7. Prepare source lookup
# --------------------------------------------------

source_lookup = source_df.set_index(
    ["class_name", "source_id"]
)

component_rows = []
component_details = []

sorted_components = sorted(
    components.items(),
    key=lambda item: str(sorted(item[1])[0])
)


# --------------------------------------------------
# 8. Generate component manifests and audit
# --------------------------------------------------

for component_number, (root, members) in enumerate(
    sorted_components,
    start=1
):

    component_id = f"COMP_{component_number:05d}"

    classes = sorted({node[0] for node in members})

    proposed_splits = sorted({
        str(source_lookup.loc[node, "split"])
        for node in members
    })

    original_file_count = sum(
        int(source_lookup.loc[node, "file_count"])
        for node in members
    )

    is_conflict = len(classes) > 1

    status = (
        "LABEL_CONFLICT_QUARANTINE"
        if is_conflict
        else "SINGLE_CLASS"
    )

    crosses_splits = len(proposed_splits) > 1

    for class_name, source_id in members:

        row = source_lookup.loc[(class_name, source_id)]

        component_rows.append({
            "component_id": component_id,
            "class_name": class_name,
            "source_id": source_id,
            "original_path": row["original_path"],
            "file_count": row["file_count"],
            "previous_proposed_split": row["split"],
            "component_status": status,
        })

    component_details.append({
        "component_id": component_id,
        "source_family_count": len(members),
        "class_count": len(classes),
        "classes": " | ".join(classes),
        "file_count": original_file_count,
        "exact_hash_count": len(root_to_hashes[root]),
        "previous_proposed_splits": " | ".join(proposed_splits),
        "crosses_previous_splits": crosses_splits,
        "status": status,
    })


# --------------------------------------------------
# 9. Save audit reports
# --------------------------------------------------

component_df = pd.DataFrame(component_rows)
audit_df = pd.DataFrame(component_details)

component_df.to_csv(COMPONENT_FILE, index=False)
audit_df.to_csv(AUDIT_FILE, index=False)


# --------------------------------------------------
# 10. Print summary
# --------------------------------------------------

print("\n========== COMPONENT AUDIT ==========")

print("Total source families:", len(component_df))
print("Total connected components:", len(audit_df))

print("\nComponent status:")
print(audit_df["status"].value_counts().to_string())

print(
    "\nComponents crossing previous proposed splits:",
    int(audit_df["crosses_previous_splits"].sum())
)

conflicts = audit_df[
    audit_df["status"] == "LABEL_CONFLICT_QUARANTINE"
]

print("\n========== LABEL CONFLICT COMPONENTS ==========")

print("Conflicting components:", len(conflicts))

if not conflicts.empty:
    print(
        conflicts[
            [
                "component_id",
                "source_family_count",
                "classes",
                "file_count",
                "exact_hash_count",
                "previous_proposed_splits",
            ]
        ].to_string(index=False)
    )

print("\nSaved:")
print(COMPONENT_FILE)
print(AUDIT_FILE)

print("\nComponent audit completed successfully.")
