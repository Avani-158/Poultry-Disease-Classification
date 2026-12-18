
"""
=========================================================
Dataset Builder
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models

Responsibilities
----------------
1. Load the audited train, validation and test manifests.
2. Validate image paths, labels and split assignments.
3. Decode and resize images using TensorFlow.
4. Apply the selected preprocessing pipeline.
5. Apply architecture-specific normalization.
6. Batch and prefetch datasets efficiently.
=========================================================
"""

from pathlib import Path

import pandas as pd
import tensorflow as tf

import config


# =====================================================
# Constants
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MANIFEST_DIR = (
    PROJECT_ROOT / "results" / "dataset_analysis"
)

MANIFEST_FILES = {
    "train": MANIFEST_DIR / "final_train_manifest.csv",
    "validation": MANIFEST_DIR / "final_validation_manifest.csv",
    "test": MANIFEST_DIR / "final_test_manifest.csv",
}

REQUIRED_COLUMNS = {
    "image_path",
    "class_name",
    "class_index",
    "split",
    "component_id",
    "source_id",
}


# =====================================================
# Architecture-specific Normalization
# =====================================================

def normalize_for_model(images, model_name):
    """
    Apply normalization appropriate for the selected model.

    Input images are expected to contain RGB pixel values
    approximately in the range [0, 255].
    """

    model_name = model_name.strip().lower()

    custom_models = {
        "cnn",
        "lenet",
        "alexnet",
        "googlenet",
    }

    if model_name in custom_models:
        return images / 255.0

    preprocessing_functions = {
        "vgg16": tf.keras.applications.vgg16.preprocess_input,
        "inceptionv3": (
            tf.keras.applications.inception_v3.preprocess_input
        ),
        "resnet50": tf.keras.applications.resnet50.preprocess_input,
        "densenet121": (
            tf.keras.applications.densenet.preprocess_input
        ),
        "mobilenetv2": (
            tf.keras.applications.mobilenet_v2.preprocess_input
        ),
    }

    if model_name in preprocessing_functions:
        return preprocessing_functions[model_name](images)

    if model_name == "efficientnetb0":
        # Keras EfficientNetB0 includes an internal Rescaling layer.
        # Keep input values in the [0, 255] range.
        return images

    raise ValueError(
        f"Unsupported model: {model_name}. "
        f"Available models: {config.MODEL_NAMES}"
    )


# =====================================================
# Model Name Validation
# =====================================================

def validate_model_name(model_name):
    """Validate and normalize the requested model name."""

    if not isinstance(model_name, str) or not model_name.strip():
        raise ValueError(
            "A valid model_name must be provided."
        )

    model_name = model_name.strip().lower()

    available_models = {
        name.lower() for name in config.MODEL_NAMES
    }

    if model_name not in available_models:
        raise ValueError(
            f"Unsupported model: {model_name}. "
            f"Available models: {config.MODEL_NAMES}"
        )

    return model_name


# =====================================================
# Manifest Validation
# =====================================================

def load_and_validate_manifest(split_name):
    """
    Load and validate one finalized dataset manifest.

    The manifest, not the original directory structure,
    determines which split an image belongs to.
    """

    if split_name not in MANIFEST_FILES:
        raise ValueError(
            f"Unsupported split: {split_name}"
        )

    manifest_path = MANIFEST_FILES[split_name]

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    try:
        dataframe = pd.read_csv(manifest_path)
    except Exception as exc:
        raise RuntimeError(
            f"Could not read manifest: {manifest_path}"
        ) from exc

    if dataframe.empty:
        raise ValueError(
            f"The {split_name} manifest is empty."
        )

    missing_columns = REQUIRED_COLUMNS - set(dataframe.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns in {manifest_path.name}: "
            f"{sorted(missing_columns)}"
        )

    # Check missing values in required fields.
    if dataframe[list(REQUIRED_COLUMNS)].isnull().any().any():
        raise ValueError(
            f"Missing values found in {manifest_path.name}."
        )

    # Check split assignment.
    actual_splits = set(dataframe["split"].astype(str).unique())

    if actual_splits != {split_name}:
        raise ValueError(
            f"Incorrect split assignment in {manifest_path.name}. "
            f"Expected '{split_name}', found {actual_splits}."
        )

    # Check class names and their indices.
    expected_mapping = {
        name: index
        for index, name in enumerate(config.CLASS_NAMES)
    }

    for row in dataframe[
        ["class_name", "class_index"]
    ].itertuples(index=False):

        class_name = str(row.class_name)

        try:
            class_index = int(row.class_index)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"Invalid class index for {class_name} "
                f"in {manifest_path.name}."
            ) from exc

        if class_name not in expected_mapping:
            raise ValueError(
                f"Unexpected class name: {class_name}"
            )

        if expected_mapping[class_name] != class_index:
            raise ValueError(
                f"Class mapping mismatch for {class_name}. "
                f"Expected {expected_mapping[class_name]}, "
                f"found {class_index}."
            )

    # Verify that a component is not assigned to multiple
    # classes or multiple splits within this manifest.
    component_assignments = (
        dataframe.groupby("component_id")
        .agg(
            class_count=("class_name", "nunique"),
            split_count=("split", "nunique"),
        )
    )

    if (
        (component_assignments["class_count"] != 1).any()
        or (component_assignments["split_count"] != 1).any()
    ):
        raise ValueError(
            f"Invalid component assignments in "
            f"{manifest_path.name}."
        )

    # Validate source-family uniqueness within each class.
    if dataframe.duplicated(
        subset=["class_name", "source_id"]
    ).any():
        raise ValueError(
            f"Duplicate source-family records found in "
            f"{manifest_path.name}."
        )

    # Resolve and validate every image path.
    resolved_paths = []

    for raw_path in dataframe["image_path"].astype(str):

        image_path = Path(raw_path).expanduser()

        if not image_path.is_absolute():
            image_path = PROJECT_ROOT / image_path

        image_path = image_path.resolve()

        if not image_path.is_file():
            raise FileNotFoundError(
                f"Image referenced by manifest does not exist: "
                f"{image_path}"
            )

        resolved_paths.append(str(image_path))

    dataframe = dataframe.copy()
    dataframe["image_path"] = resolved_paths

    # Ensure an image is not accidentally listed twice.
    if dataframe["image_path"].duplicated().any():
        raise ValueError(
            f"Duplicate image paths found in "
            f"{manifest_path.name}."
        )

    # Check class distribution and report.
    observed_classes = set(dataframe["class_name"].unique())
    expected_classes = set(config.CLASS_NAMES)

    if observed_classes != expected_classes:
        raise ValueError(
            f"Class mismatch in {manifest_path.name}. "
            f"Expected {expected_classes}, found {observed_classes}."
        )

    print(
        f"Validated {split_name}: "
        f"{len(dataframe)} images"
    )

    for class_name in config.CLASS_NAMES:
        count = int(
            (dataframe["class_name"] == class_name).sum()
        )
        print(f"  {class_name}: {count}")

    return dataframe


# =====================================================
# Decode and Resize Images
# =====================================================

def decode_and_resize_image(image_path, label):
    """
    Read an image from disk, decode it as RGB and resize it.

    Output pixel values remain in the [0, 255] range.
    """

    image_bytes = tf.io.read_file(image_path)

    image = tf.io.decode_image(
        image_bytes,
        channels=config.CHANNELS,
        expand_animations=False,
    )

    # Decode_image has a dynamic shape. Explicitly set
    # the channel dimension for downstream TensorFlow ops.
    image.set_shape([None, None, config.CHANNELS])

    image = tf.image.resize(
        image,
        config.IMAGE_SIZE,
        method="bilinear",
        antialias=True,
    )

    image = tf.cast(image, tf.float32)

    label = tf.cast(label, tf.int32)

    return image, label


# =====================================================
# Create TensorFlow Dataset from Manifest
# =====================================================

def create_dataset(dataframe, split_name):
    """
    Construct a tf.data.Dataset from validated manifest rows.

    Training records are shuffled before decoding.
    Validation and test records retain deterministic order.
    """

    image_paths = dataframe["image_path"].to_numpy(
        dtype=str
    )

    labels = dataframe["class_index"].to_numpy(
        dtype="int32"
    )

    dataset = tf.data.Dataset.from_tensor_slices(
        (image_paths, labels)
    )

    if split_name == "train":
        dataset = dataset.shuffle(
            buffer_size=len(dataframe),
            seed=config.RANDOM_SEED,
            reshuffle_each_iteration=True,
        )

    dataset = dataset.map(
        decode_and_resize_image,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=(split_name != "train"),
    )

    dataset = dataset.batch(
        config.BATCH_SIZE,
        drop_remainder=False,
    )

    return dataset


# =====================================================
# Apply Preprocessing and Normalization
# =====================================================

def apply_preprocessing(
    dataset,
    preprocessing_pipeline,
    model_name,
    training=False,
):
    """
    Apply selected preprocessing followed by
    architecture-specific normalization.

    Random augmentation is enabled only for training data.
    """

    if (
        preprocessing_pipeline is not None
        and not callable(preprocessing_pipeline)
    ):
        raise TypeError(
            "preprocessing_pipeline must be callable or None."
        )

    def process_batch(images, labels):

        if preprocessing_pipeline is not None:
            images = preprocessing_pipeline(
                images,
                training=training,
            )

        images = normalize_for_model(
            images,
            model_name,
        )

        return images, labels

    return dataset.map(
        process_batch,
        num_parallel_calls=tf.data.AUTOTUNE,
        deterministic=(not training),
    )


# =====================================================
# Main Dataset Builder
# =====================================================

def load_datasets(
    preprocessing_pipeline=None,
    model_name=None,
):
    """
    Load and prepare the finalized train, validation and test
    datasets using the audited image manifests.

    Returns:
        train_ds
        val_ds
        test_ds
        class_names
    """

    model_name = validate_model_name(model_name)

    print("\n" + "=" * 65)
    print("LOADING AUDITED POULTRY DISEASE DATASETS")
    print("=" * 65)

    # -------------------------------------------------
    # 1. Load and validate finalized manifests
    # -------------------------------------------------

    print("\n[1/5] Loading and validating manifests...")

    train_df = load_and_validate_manifest("train")
    val_df = load_and_validate_manifest("validation")
    test_df = load_and_validate_manifest("test")

    # -------------------------------------------------
    # 2. Verify split-level source-family separation
    # -------------------------------------------------

    print("\n[2/5] Checking split separation...")

    split_frames = {
        "train": train_df,
        "validation": val_df,
        "test": test_df,
    }

    source_sets = {
        split: set(
            zip(
                dataframe["class_name"],
                dataframe["source_id"],
            )
        )
        for split, dataframe in split_frames.items()
    }

    split_names = list(source_sets)

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):

            first = split_names[i]
            second = split_names[j]

            overlap = source_sets[first] & source_sets[second]

            if overlap:
                raise ValueError(
                    f"Source-family leakage detected between "
                    f"{first} and {second}: "
                    f"{len(overlap)} overlapping source families."
                )

    component_sets = {
        split: set(dataframe["component_id"])
        for split, dataframe in split_frames.items()
    }

    for i in range(len(split_names)):
        for j in range(i + 1, len(split_names)):

            first = split_names[i]
            second = split_names[j]

            overlap = (
                component_sets[first] & component_sets[second]
            )

            if overlap:
                raise ValueError(
                    f"Component leakage detected between "
                    f"{first} and {second}: "
                    f"{len(overlap)} overlapping components."
                )

    all_paths = [
        set(dataframe["image_path"])
        for dataframe in split_frames.values()
    ]

    if (
        (all_paths[0] & all_paths[1])
        or (all_paths[0] & all_paths[2])
        or (all_paths[1] & all_paths[2])
    ):
        raise ValueError(
            "An image path appears in more than one split."
        )

    print("Source-family separation: PASS")
    print("Component separation    : PASS")
    print("Image-path separation   : PASS")

    # -------------------------------------------------
    # 3. Create datasets
    # -------------------------------------------------

    print("\n[3/5] Creating TensorFlow datasets...")

    train_ds = create_dataset(train_df, "train")
    val_ds = create_dataset(val_df, "validation")
    test_ds = create_dataset(test_df, "test")

    class_names = list(config.CLASS_NAMES)

    print("\nClass mapping:")

    for index, class_name in enumerate(class_names):
        print(f"{index}: {class_name}")

    # -------------------------------------------------
    # 4. Apply preprocessing and normalization
    # -------------------------------------------------

    print("\n[4/5] Applying preprocessing and normalization...")

    print(f"Selected model: {model_name}")

    train_ds = apply_preprocessing(
        train_ds,
        preprocessing_pipeline,
        model_name,
        training=True,
    )

    val_ds = apply_preprocessing(
        val_ds,
        preprocessing_pipeline,
        model_name,
        training=False,
    )

    test_ds = apply_preprocessing(
        test_ds,
        preprocessing_pipeline,
        model_name,
        training=False,
    )

    # -------------------------------------------------
    # 5. Prefetch
    # -------------------------------------------------

    print("\n[5/5] Configuring dataset prefetching...")

    # Prefetch one batch to keep memory usage controlled
    # on the available laptop GPU and system RAM.
    train_ds = train_ds.prefetch(1)
    val_ds = val_ds.prefetch(1)
    test_ds = test_ds.prefetch(1)

    # -------------------------------------------------
    # Summary
    # -------------------------------------------------

    print("\n" + "=" * 65)
    print("DATASET PIPELINE READY")
    print("=" * 65)

    print(f"Model      : {model_name}")
    print(f"Image size : {config.IMAGE_SIZE}")
    print(f"Batch size : {config.BATCH_SIZE}")
    print(f"Classes    : {class_names}")

    print("\nManifest image counts:")
    print(f"Train      : {len(train_df)}")
    print(f"Validation : {len(val_df)}")
    print(f"Test       : {len(test_df)}")
    print(f"Total      : {len(train_df) + len(val_df) + len(test_df)}")

    print("\nDatasets prepared successfully.")

    return train_ds, val_ds, test_ds, class_names
