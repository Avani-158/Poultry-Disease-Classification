"""
=========================================================
Dataset Builder
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models

Responsibilities
----------------
1. Load Train, Validation and Test datasets
2. Apply selected preprocessing pipeline
3. Batch the dataset
4. Reduce dataset size (Experiments)
5. Prefetch for faster training
=========================================================
"""

import math
import tensorflow as tf


from config import (
    TRAIN_DIR,
    VAL_DIR,
    TEST_DIR,
    IMAGE_SIZE,
    BATCH_SIZE,
    RANDOM_SEED,
    TRAIN_IMAGES,
    VAL_IMAGES,
    TEST_IMAGES
)


def load_datasets(preprocessing_pipeline=None):

    # ---------------------------------------------------
    # Load datasets
    # ---------------------------------------------------

    train_ds = tf.keras.utils.image_dataset_from_directory(
        TRAIN_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=True,
        seed=RANDOM_SEED
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        VAL_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        TEST_DIR,
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    class_names = train_ds.class_names

    # ---------------------------------------------------
    # Apply preprocessing
    # ---------------------------------------------------

    if preprocessing_pipeline is not None:

        train_ds = train_ds.map(
            lambda x, y: (
                preprocessing_pipeline(x, training=True),
                y
            ),
            num_parallel_calls=4
        )

        val_ds = val_ds.map(
            lambda x, y: (
                preprocessing_pipeline(x, training=False),
                y
            ),
            num_parallel_calls=2
        )

        test_ds = test_ds.map(
            lambda x, y: (
                preprocessing_pipeline(x, training=False),
                y
            ),
            num_parallel_calls=2
        )

    # ---------------------------------------------------
    # Reduce dataset size for experiments
    # ---------------------------------------------------

    train_batches = math.ceil(TRAIN_IMAGES / BATCH_SIZE)

    train_ds = train_ds.take(train_batches)

# Keep complete validation and test datasets

    # ---------------------------------------------------
    # Prefetch
    # ---------------------------------------------------

    train_ds = train_ds.prefetch(2)

    val_ds = val_ds.prefetch(1)

    test_ds = test_ds.prefetch(1)

    return train_ds, val_ds, test_ds, class_names