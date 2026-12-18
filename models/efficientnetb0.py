
"""
=========================================================
EfficientNetB0
Transfer Learning
=========================================================

Uses ImageNet-pretrained EfficientNetB0 as a frozen feature
extractor with a custom classification head.
"""

import tensorflow as tf

from config import IMAGE_SIZE, CHANNELS


def build_model(num_classes):
    """
    Build an EfficientNetB0 transfer-learning classifier.

    Args:
        num_classes (int): Number of target classes.

    Returns:
        tf.keras.Model: EfficientNetB0 classification model.
    """

    if not isinstance(num_classes, int) or isinstance(num_classes, bool):
        raise TypeError("num_classes must be an integer.")

    if num_classes <= 0:
        raise ValueError("num_classes must be greater than zero.")

    input_shape = (*IMAGE_SIZE, CHANNELS)

    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=input_shape
    )

    # Freeze pretrained feature extractor.
    base_model.trainable = False

    inputs = tf.keras.Input(
        shape=input_shape,
        name="input_image"
    )

    # Keep the pretrained backbone in inference mode.
    x = base_model(inputs, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D(
        name="global_average_pooling"
    )(x)

    x = tf.keras.layers.Dropout(
        0.3,
        name="classifier_dropout"
    )(x)

    outputs = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        dtype="float32",
        name="predictions"
    )(x)

    model = tf.keras.Model(
        inputs=inputs,
        outputs=outputs,
        name="efficientnetb0_transfer"
    )

    return model
