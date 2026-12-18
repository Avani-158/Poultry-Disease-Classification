
"""
=========================================================
Custom CNN Model
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models
Architecture:
    - Three convolutional blocks
    - Batch Normalization
    - Max Pooling
    - Global Average Pooling
    - Dense classification head
=========================================================
"""

import tensorflow as tf

from config import IMAGE_SIZE, CHANNELS


def build_model(num_classes):
    """
    Build a custom CNN for poultry disease classification.

    Parameters
    ----------
    num_classes : int
        Number of output classes.

    Returns
    -------
    tensorflow.keras.Model
        Compiled-independent CNN architecture.
    """

    if isinstance(num_classes, bool) or not isinstance(num_classes, int):
        raise TypeError("num_classes must be a positive integer.")

    if num_classes <= 0:
        raise ValueError("num_classes must be greater than zero.")

    inputs = tf.keras.Input(
        shape=(*IMAGE_SIZE, CHANNELS),
        name="input_image",
    )

    x = inputs

    # =====================================================
    # Convolutional Block 1
    # =====================================================

    x = tf.keras.layers.Conv2D(
        32,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name="conv1",
    )(x)

    x = tf.keras.layers.BatchNormalization(
        name="bn1"
    )(x)

    x = tf.keras.layers.Activation(
        "relu",
        name="relu1",
    )(x)

    x = tf.keras.layers.MaxPooling2D(
        pool_size=2,
        name="pool1",
    )(x)

    # =====================================================
    # Convolutional Block 2
    # =====================================================

    x = tf.keras.layers.Conv2D(
        64,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name="conv2",
    )(x)

    x = tf.keras.layers.BatchNormalization(
        name="bn2"
    )(x)

    x = tf.keras.layers.Activation(
        "relu",
        name="relu2",
    )(x)

    x = tf.keras.layers.MaxPooling2D(
        pool_size=2,
        name="pool2",
    )(x)

    # =====================================================
    # Convolutional Block 3
    # =====================================================

    x = tf.keras.layers.Conv2D(
        128,
        kernel_size=3,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name="conv3",
    )(x)

    x = tf.keras.layers.BatchNormalization(
        name="bn3"
    )(x)

    x = tf.keras.layers.Activation(
        "relu",
        name="relu3",
    )(x)

    x = tf.keras.layers.MaxPooling2D(
        pool_size=2,
        name="pool3",
    )(x)

    # =====================================================
    # Classification Head
    # =====================================================

    x = tf.keras.layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(x)

    x = tf.keras.layers.Dense(
        128,
        activation="relu",
        kernel_initializer="he_normal",
        name="dense",
    )(x)

    x = tf.keras.layers.Dropout(
        0.4,
        name="dropout",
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
        name="custom_cnn",
    )

    return model
