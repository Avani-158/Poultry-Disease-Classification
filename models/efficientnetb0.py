"""
=========================================================
EfficientNetB0
Transfer Learning
=========================================================
"""

import tensorflow as tf


def build_model(num_classes):

    base_model = tf.keras.applications.EfficientNetB0(
        include_top=False,
        weights="imagenet",
        input_shape=(224, 224, 3)
    )

    base_model.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))

    x = base_model(inputs, training=False)

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.3)(x)

    outputs = tf.keras.layers.Dense(
    num_classes,
    activation="softmax",
    dtype="float32"
)(x)

    model = tf.keras.Model(
        inputs,
        outputs,
        name="EfficientNetB0"
    )

    return model