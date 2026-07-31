"""
=========================================================
GoogLeNet (Simplified)
=========================================================
"""

import tensorflow as tf


def inception_block(x, f1, f3_in, f3_out, f5_in, f5_out, pool_proj):

    path1 = tf.keras.layers.Conv2D(f1, (1,1), activation="relu", padding="same")(x)

    path2 = tf.keras.layers.Conv2D(f3_in, (1,1), activation="relu", padding="same")(x)
    path2 = tf.keras.layers.Conv2D(f3_out, (3,3), activation="relu", padding="same")(path2)

    path3 = tf.keras.layers.Conv2D(f5_in, (1,1), activation="relu", padding="same")(x)
    path3 = tf.keras.layers.Conv2D(f5_out, (5,5), activation="relu", padding="same")(path3)

    path4 = tf.keras.layers.MaxPooling2D((3,3), strides=1, padding="same")(x)
    path4 = tf.keras.layers.Conv2D(pool_proj, (1,1), activation="relu", padding="same")(path4)

    return tf.keras.layers.Concatenate()(
        [path1, path2, path3, path4]
    )


def build_model(num_classes):

    inputs = tf.keras.Input(shape=(224,224,3))

    x = tf.keras.layers.Conv2D(
        64,
        (7,7),
        strides=2,
        padding="same",
        activation="relu"
    )(inputs)

    x = tf.keras.layers.MaxPooling2D(
        (3,3),
        strides=2,
        padding="same"
    )(x)

    x = inception_block(
        x,
        64,
        96,
        128,
        16,
        32,
        32
    )

    x = inception_block(
        x,
        128,
        128,
        192,
        32,
        96,
        64
    )

    x = tf.keras.layers.GlobalAveragePooling2D()(x)

    x = tf.keras.layers.Dropout(0.4)(x)

    outputs = tf.keras.layers.Dense(
    num_classes,
    activation="softmax",
    dtype="float32"
)(x)

    model = tf.keras.Model(
        inputs,
        outputs,
        name="GoogLeNet"
    )

    return model