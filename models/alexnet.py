"""
=========================================================
AlexNet
=========================================================
"""

import tensorflow as tf


def build_model(num_classes):

    model = tf.keras.Sequential([

        tf.keras.layers.Input(shape=(224, 224, 3)),

        tf.keras.layers.Conv2D(
            96,
            (11, 11),
            strides=4,
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D(
            pool_size=(3, 3),
            strides=2
        ),

        tf.keras.layers.Conv2D(
            256,
            (5, 5),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D(
            pool_size=(3, 3),
            strides=2
        ),

        tf.keras.layers.Conv2D(
            384,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.Conv2D(
            384,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.Conv2D(
            256,
            (3, 3),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.MaxPooling2D(
            pool_size=(3, 3),
            strides=2
        ),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            1024,
            activation="relu"
        ),

        tf.keras.layers.Dropout(0.5),

        tf.keras.layers.Dense(
            512,
            activation="relu"
        ),

        tf.keras.layers.Dropout(0.5),

        tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32"
    )

    ])

    return model