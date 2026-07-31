"""
=========================================================
LeNet-5
=========================================================
"""

import tensorflow as tf


def build_model(num_classes):

    model = tf.keras.Sequential([

        tf.keras.layers.Input(shape=(224, 224, 3)),

        tf.keras.layers.Conv2D(
            6,
            (5, 5),
            activation="relu",
            padding="same"
        ),

        tf.keras.layers.AveragePooling2D(
            pool_size=(2, 2)
        ),

        tf.keras.layers.Conv2D(
            16,
            (5, 5),
            activation="relu"
        ),

        tf.keras.layers.AveragePooling2D(
            pool_size=(2, 2)
        ),

        tf.keras.layers.Flatten(),

        tf.keras.layers.Dense(
            120,
            activation="relu"
        ),

        tf.keras.layers.Dense(
            84,
            activation="relu"
        ),

        tf.keras.layers.Dense(
    num_classes,
    activation="softmax",
    dtype="float32"
)

    ])

    return model