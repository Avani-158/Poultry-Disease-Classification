"""
=========================================================
Custom CNN Model
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models
=========================================================
"""

import tensorflow as tf


def build_model(num_classes):

    model = tf.keras.Sequential([

        # Block 1
        tf.keras.layers.Conv2D(
            32,
            (3, 3),
            activation="relu",
            padding="same",
            input_shape=(224, 224, 3)
        ),

        tf.keras.layers.MaxPooling2D(
            (2, 2)
        ),

        # Block 2
        tf.keras.layers.Conv2D(
            64,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D(
            (2, 2)
        ),

        # Block 3
        tf.keras.layers.Conv2D(
            128,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D(
            (2, 2)
        ),

        # Classification Head
        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            256,
            activation="relu"
        ),

        tf.keras.layers.Dropout(
            0.5
        ),

        tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32"
    )

    ])

    return model