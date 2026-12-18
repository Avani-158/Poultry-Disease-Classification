
"""
=========================================================
Basic Preprocessing Pipeline
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models

Pipeline:
    1. Preserve the decoded and resized RGB image.

Image resizing is handled by dataset_builder.py.
Architecture-specific normalization is handled separately.
=========================================================
"""

import tensorflow as tf


def get_preprocessing_pipeline():
    """
    Return the basic preprocessing pipeline.

    The basic pipeline performs no additional image
    transformations. It provides the common baseline
    against which enhanced and advanced preprocessing
    are compared.

    Returns:
        tf.keras.Sequential: Identity preprocessing pipeline.
    """

    pipeline = tf.keras.Sequential(
        [
            tf.keras.layers.Activation(
                "linear",
                name="identity",
            )
        ],
        name="basic_preprocessing",
    )

    return pipeline
