"""
=========================================================
Advanced Preprocessing Pipeline
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models

Pipeline

CLAHE
↓

Gamma Correction
↓

Resize

↓

Rescale

↓

Rotation

↓

Horizontal Flip

↓

Zoom

↓

Translation

↓

Brightness

↓

Contrast
=========================================================
"""

import cv2
import numpy as np
import tensorflow as tf

from config import IMAGE_SIZE


# =====================================================
# CLAHE
# =====================================================

def apply_clahe(image):

    image = image.astype(np.uint8)

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    l = clahe.apply(l)

    lab = cv2.merge((l, a, b))

    image = cv2.cvtColor(
        lab,
        cv2.COLOR_LAB2RGB
    )

    return image


# =====================================================
# Gamma Correction
# =====================================================

def gamma_correction(image, gamma=1.2):

    inv_gamma = 1.0 / gamma

    table = np.array([
        ((i / 255.0) ** inv_gamma) * 255
        for i in np.arange(256)
    ]).astype("uint8")

    return cv2.LUT(image, table)


# =====================================================
# OpenCV Enhancement
# =====================================================

def enhance_image(image):

    image = apply_clahe(image)

    image = gamma_correction(image)

    return image


# =====================================================
# TensorFlow Pipeline
# =====================================================

def get_preprocessing_pipeline():

    pipeline = tf.keras.Sequential([

        tf.keras.layers.Resizing(
            IMAGE_SIZE[0],
            IMAGE_SIZE[1]
        ),

        tf.keras.layers.Rescaling(
            1.0 / 255
        ),

        tf.keras.layers.RandomRotation(
            0.05
        ),

        tf.keras.layers.RandomFlip(
            "horizontal"
        ),

        tf.keras.layers.RandomZoom(
            0.10
        ),

        tf.keras.layers.RandomTranslation(
            0.05,
            0.05
        ),

        tf.keras.layers.RandomBrightness(
            0.10
        ),

        tf.keras.layers.RandomContrast(
            0.10
        )

    ], name="Advanced_Preprocessing")

    return pipeline