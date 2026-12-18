
"""
=========================================================
GoogLeNet-Inspired Architecture
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models

Architecture:
- Initial convolutional stem
- Multiple Inception modules
- Parallel 1x1, 3x3 and 5x5 convolution branches
- Max-pooling projection branch
- Global Average Pooling
- Dropout classification head

Note:
This is a lightweight GoogLeNet-inspired implementation,
not an exact reproduction of the original GoogLeNet.
=========================================================
"""

import tensorflow as tf

from config import IMAGE_SIZE, CHANNELS


def _conv_bn_relu(x, filters, kernel_size, strides=1, name=None):
    """Apply convolution, batch normalization and ReLU."""

    x = tf.keras.layers.Conv2D(
        filters=filters,
        kernel_size=kernel_size,
        strides=strides,
        padding="same",
        use_bias=False,
        kernel_initializer="he_normal",
        name=f"{name}_conv" if name else None,
    )(x)

    x = tf.keras.layers.BatchNormalization(
        name=f"{name}_bn" if name else None,
    )(x)

    return tf.keras.layers.Activation(
        "relu",
        name=f"{name}_relu" if name else None,
    )(x)


def inception_block(
    x,
    f1,
    f3_in,
    f3_out,
    f5_in,
    f5_out,
    pool_proj,
    name,
):
    """
    Build an Inception module with four parallel branches.
    """

    # Branch 1: 1x1 convolution
    path1 = _conv_bn_relu(
        x,
        f1,
        1,
        name=f"{name}_branch1",
    )

    # Branch 2: 1x1 -> 3x3 convolution
    path2 = _conv_bn_relu(
        x,
        f3_in,
        1,
        name=f"{name}_branch2_reduce",
    )

    path2 = _conv_bn_relu(
        path2,
        f3_out,
        3,
        name=f"{name}_branch2",
    )

    # Branch 3: 1x1 -> 5x5 convolution
    path3 = _conv_bn_relu(
        x,
        f5_in,
        1,
        name=f"{name}_branch3_reduce",
    )

    path3 = _conv_bn_relu(
        path3,
        f5_out,
        5,
        name=f"{name}_branch3",
    )

    # Branch 4: 3x3 max pooling -> 1x1 projection
    path4 = tf.keras.layers.MaxPooling2D(
        pool_size=3,
        strides=1,
        padding="same",
        name=f"{name}_branch4_pool",
    )(x)

    path4 = _conv_bn_relu(
        path4,
        pool_proj,
        1,
        name=f"{name}_branch4",
    )

    return tf.keras.layers.Concatenate(
        axis=-1,
        name=f"{name}_concat",
    )([path1, path2, path3, path4])


def build_model(num_classes):
    """
    Build a lightweight GoogLeNet-inspired model.

    Parameters
    ----------
    num_classes : int
        Number of output classes.

    Returns
    -------
    tensorflow.keras.Model
        GoogLeNet-inspired classification model.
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
    # Initial Convolutional Stem
    # =====================================================

    x = _conv_bn_relu(
        inputs,
        64,
        7,
        strides=2,
        name="stem_conv1",
    )

    x = tf.keras.layers.MaxPooling2D(
        pool_size=3,
        strides=2,
        padding="same",
        name="stem_pool1",
    )(x)

    x = _conv_bn_relu(
        x,
        64,
        1,
        name="stem_conv2",
    )

    x = _conv_bn_relu(
        x,
        192,
        3,
        name="stem_conv3",
    )

    x = tf.keras.layers.MaxPooling2D(
        pool_size=3,
        strides=2,
        padding="same",
        name="stem_pool2",
    )(x)

    # =====================================================
    # Inception Stage 1
    # =====================================================

    x = inception_block(
        x,
        64,
        96,
        128,
        16,
        32,
        32,
        name="inception_3a",
    )

    x = inception_block(
        x,
        128,
        128,
        192,
        32,
        96,
        64,
        name="inception_3b",
    )

    x = tf.keras.layers.MaxPooling2D(
        pool_size=3,
        strides=2,
        padding="same",
        name="inception_pool1",
    )(x)

    # =====================================================
    # Inception Stage 2
    # =====================================================

    x = inception_block(
        x,
        192,
        96,
        208,
        16,
        48,
        64,
        name="inception_4a",
    )

    x = inception_block(
        x,
        160,
        112,
        224,
        24,
        64,
        64,
        name="inception_4b",
    )

    x = tf.keras.layers.MaxPooling2D(
        pool_size=3,
        strides=2,
        padding="same",
        name="inception_pool2",
    )(x)

    # =====================================================
    # Inception Stage 3
    # =====================================================

    x = inception_block(
        x,
        128,
        128,
        256,
        24,
        64,
        64,
        name="inception_5a",
    )

    x = inception_block(
        x,
        128,
        128,
        256,
        24,
        64,
        64,
        name="inception_5b",
    )

    # =====================================================
    # Classification Head
    # =====================================================

    x = tf.keras.layers.GlobalAveragePooling2D(
        name="global_average_pooling",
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
        name="googlenet_inspired",
    )

    return model
