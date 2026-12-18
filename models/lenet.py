
"""
=========================================================
LeNet-5 Inspired Architecture
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models

Adaptation:
- Accepts 224x224 RGB images
- Resizes internally to 32x32
- Uses LeNet-style convolution and average pooling
- Uses tanh activations
- Uses a four-class classification head
=========================================================
"""

import tensorflow as tf

from config import IMAGE_SIZE, CHANNELS


def build_model(num_classes):
    """
    Build a LeNet-5-inspired image classification model.

    Parameters
    ----------
    num_classes : int
        Number of output classes.

    Returns
    -------
    tensorflow.keras.Model
        LeNet-style classification model.
    """

    if isinstance(num_classes, bool) or not isinstance(num_classes, int):
        raise TypeError("num_classes must be a positive integer.")

    if num_classes <= 0:
        raise ValueError("num_classes must be greater than zero.")

    inputs = tf.keras.Input(
        shape=(*IMAGE_SIZE, CHANNELS),
        name="input_image",
    )

    # =====================================================
    # Input Adaptation
    # =====================================================

    x = tf.keras.layers.Resizing(
        32,
        32,
        interpolation="bilinear",
        name="input_resize",
    )(inputs)

    # =====================================================
    # C1 - First Convolutional Layer
    # =====================================================

    x = tf.keras.layers.Conv2D(
        filters=6,
        kernel_size=5,
        padding="valid",
        activation="tanh",
        name="conv1",
    )(x)

    # S2 - Average Pooling
    x = tf.keras.layers.AveragePooling2D(
        pool_size=2,
        strides=2,
        name="pool1",
    )(x)

    # =====================================================
    # C3 - Second Convolutional Layer
    # =====================================================

    x = tf.keras.layers.Conv2D(
        filters=16,
        kernel_size=5,
        padding="valid",
        activation="tanh",
        name="conv2",
    )(x)

    # S4 - Average Pooling
    x = tf.keras.layers.AveragePooling2D(
        pool_size=2,
        strides=2,
        name="pool2",
    )(x)

    # =====================================================
    # Classification Head
    # =====================================================

    x = tf.keras.layers.Flatten(
        name="flatten",
    )(x)

    x = tf.keras.layers.Dense(
        120,
        activation="tanh",
        name="dense1",
    )(x)

    x = tf.keras.layers.Dense(
        84,
        activation="tanh",
        name="dense2",
    )(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32",
        name="predictions",
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="lenet5",
    )

    return model
