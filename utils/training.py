"""
=========================================================
Universal Training Engine
=========================================================
"""

import tensorflow as tf

from config import (
    LEARNING_RATE,
    EPOCHS
)

from utils.callbacks import get_callbacks


def train_model(
        model,
        train_ds,
        val_ds,
        model_name,
        preprocessing_name
):

    model.compile(

        optimizer=tf.keras.optimizers.Adam(
            learning_rate=LEARNING_RATE
        ),

        loss="sparse_categorical_crossentropy",

        metrics=[

            "accuracy"

        ]

    )

    history = model.fit(

        train_ds,

        validation_data=val_ds,

        epochs=EPOCHS,

        callbacks=get_callbacks(model_name, preprocessing_name)

    )

   

    return history