"""
=========================================================
Enhanced Preprocessing Pipeline
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models

Pipeline

Resize
↓

Rescale

↓

Random Rotation

↓

Random Horizontal Flip

↓

Random Zoom

↓

Random Translation

↓

Random Brightness

↓

Random Contrast
=========================================================
"""

import tensorflow as tf

from config import IMAGE_SIZE


def get_preprocessing_pipeline():
    """
    Returns the preprocessing pipeline
    for the Enhanced experiment.
    """

    pipeline = tf.keras.Sequential([

        # Resize
        tf.keras.layers.Resizing(
            IMAGE_SIZE[0],
            IMAGE_SIZE[1]
        ),

        # Normalize
        tf.keras.layers.Rescaling(
            1.0 / 255
        ),

        # Data Augmentation
        tf.keras.layers.RandomRotation(
            factor=0.05
        ),

        tf.keras.layers.RandomFlip(
            mode="horizontal"
        ),

        tf.keras.layers.RandomZoom(
            height_factor=0.10,
            width_factor=0.10
        ),

        tf.keras.layers.RandomTranslation(
            height_factor=0.05,
            width_factor=0.05
        ),

        tf.keras.layers.RandomBrightness(
            factor=0.10
        ),

        tf.keras.layers.RandomContrast(
            factor=0.10
        )

    ], name="Enhanced_Preprocessing")

    return pipeline