
"""
=========================================================
Enhanced Preprocessing Pipeline
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models

Pipeline:
    1. Random Rotation
    2. Random Horizontal Flip
    3. Random Zoom
    4. Random Translation
    5. Random Brightness
    6. Random Contrast

Image resizing is handled by dataset_builder.py.
Architecture-specific normalization is handled separately.
=========================================================
"""

import tensorflow as tf


def get_preprocessing_pipeline():
    """
    Return the enhanced preprocessing pipeline.

    Random augmentation is active only when the pipeline
    is called with training=True.

    Input:
        Resized RGB images with pixel values in [0, 255].

    Returns:
        tf.keras.Sequential: Enhanced preprocessing pipeline.
    """

    pipeline = tf.keras.Sequential(
        [
            tf.keras.layers.RandomRotation(
                factor=0.05,
                name="random_rotation",
            ),

            tf.keras.layers.RandomFlip(
                mode="horizontal",
                name="random_horizontal_flip",
            ),

            tf.keras.layers.RandomZoom(
                height_factor=0.10,
                width_factor=0.10,
                name="random_zoom",
            ),

            tf.keras.layers.RandomTranslation(
                height_factor=0.05,
                width_factor=0.05,
                name="random_translation",
            ),

            tf.keras.layers.RandomBrightness(
                factor=0.10,
                value_range=(0, 255),
                name="random_brightness",
            ),

            tf.keras.layers.RandomContrast(
                factor=0.10,
                name="random_contrast",
            ),
        ],
        name="enhanced_preprocessing",
    )

    return pipeline
