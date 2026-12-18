
"""
=========================================================
AlexNet-Inspired Architecture
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models

Architecture:
- Five convolutional layers
- Three max-pooling layers
- Two fully connected layers
- Dropout regularization
- Float32 classification output

Adaptation:
- Input resolution: 224x224 RGB
- Reduced fully connected layers for resource efficiency
=========================================================
"""

import tensorflow as tf

from config import IMAGE_SIZE, CHANNELS


def build_model(num_classes):
    """
    Build an AlexNet-inspired image classification model.

    Parameters
    ----------
    num_classes : int
        Number of output classes.

    Returns
    -------
    tensorflow.keras.Model
        AlexNet-style classification model.
    """

    if isinstance(num_classes, bool) or not isinstance(num_classes, int):
        raise TypeError("num_classes must be a positive integer.")

    if num_classes <= 0:
        raise ValueError("num_classes must be greater than zero.")

    model = tf.keras.Sequential(
        [
            tf.keras.Input(
                shape=(*IMAGE_SIZE, CHANNELS),
                name="input_image",
            ),

            # =================================================
            # Convolutional Block 1
            # =================================================

            tf.keras.layers.Conv2D(
                96,
                kernel_size=11,
                strides=4,
                activation="relu",
                padding="same",
                name="conv1",
            ),

            tf.keras.layers.MaxPooling2D(
                pool_size=3,
                strides=2,
                name="pool1",
            ),

            # =================================================
            # Convolutional Block 2
            # =================================================

            tf.keras.layers.Conv2D(
                256,
                kernel_size=5,
                activation="relu",
                padding="same",
                name="conv2",
            ),

            tf.keras.layers.MaxPooling2D(
                pool_size=3,
                strides=2,
                name="pool2",
            ),

            # =================================================
            # Convolutional Block 3
            # =================================================

            tf.keras.layers.Conv2D(
                384,
                kernel_size=3,
                activation="relu",
                padding="same",
                name="conv3",
            ),

            # =================================================
            # Convolutional Block 4
            # =================================================

            tf.keras.layers.Conv2D(
                384,
                kernel_size=3,
                activation="relu",
                padding="same",
                name="conv4",
            ),

            # =================================================
            # Convolutional Block 5
            # =================================================

            tf.keras.layers.Conv2D(
                256,
                kernel_size=3,
                activation="relu",
                padding="same",
                name="conv5",
            ),

            tf.keras.layers.MaxPooling2D(
                pool_size=3,
                strides=2,
                name="pool3",
            ),

            # =================================================
            # Classification Head
            # =================================================

            tf.keras.layers.Flatten(
                name="flatten",
            ),

            tf.keras.layers.Dense(
                1024,
                activation="relu",
                name="fc1",
            ),

            tf.keras.layers.Dropout(
                0.5,
                name="dropout1",
            ),

            tf.keras.layers.Dense(
                512,
                activation="relu",
                name="fc2",
            ),

            tf.keras.layers.Dropout(
                0.5,
                name="dropout2",
            ),

            tf.keras.layers.Dense(
                num_classes,
                activation="softmax",
                dtype="float32",
                name="predictions",
            ),
        ],
        name="alexnet",
    )

    return model
