"""
=========================================================
Basic Preprocessing Pipeline
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models

Pipeline

Resize
↓

Rescale (1/255)
=========================================================
"""

import tensorflow as tf

from config import IMAGE_SIZE


def get_preprocessing_pipeline():
    """
    Returns the preprocessing pipeline for
    the Basic experiment.
    """

    pipeline = tf.keras.Sequential([

        tf.keras.layers.Resizing(
            IMAGE_SIZE[0],
            IMAGE_SIZE[1]
        ),

        tf.keras.layers.Rescaling(
            1.0 / 255
        )

    ], name="Basic_Preprocessing")

    return pipeline