
"""
=========================================================
Advanced Preprocessing Pipeline
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models

Pipeline:
    1. CLAHE on LAB luminance channel
    2. Gamma Correction
    3. Random Rotation
    4. Random Horizontal Flip
    5. Random Zoom
    6. Random Translation
    7. Random Brightness
    8. Random Contrast

Image resizing is handled by dataset_builder.py.
Architecture-specific normalization is handled separately.
=========================================================
"""

import cv2
import numpy as np
import tensorflow as tf


# =====================================================
# CLAHE
# =====================================================

def apply_clahe(image):
    """
    Apply CLAHE to the luminance channel of an RGB image.

    Args:
        image (np.ndarray): RGB image with pixel values
                            in the range [0, 255].

    Returns:
        np.ndarray: CLAHE-enhanced RGB image.
    """

    image = np.clip(image, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)

    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8),
    )

    enhanced_l = clahe.apply(l_channel)

    enhanced_lab = cv2.merge(
        (enhanced_l, a_channel, b_channel)
    )

    enhanced_rgb = cv2.cvtColor(
        enhanced_lab,
        cv2.COLOR_LAB2RGB,
    )

    return enhanced_rgb


# =====================================================
# Gamma Correction
# =====================================================

def gamma_correction(image, gamma=1.2):
    """
    Apply gamma correction to an RGB image.

    Gamma greater than 1 brightens the image using
    the inverse-gamma lookup-table formulation.

    Args:
        image (np.ndarray): Input RGB image.
        gamma (float): Positive gamma correction factor.

    Returns:
        np.ndarray: Gamma-corrected RGB image.
    """

    if not np.isfinite(gamma) or gamma <= 0:
        raise ValueError(
            "Gamma must be a finite value greater than zero."
        )

    image = np.clip(image, 0, 255).astype(np.uint8)

    inverse_gamma = 1.0 / gamma

    table = np.array(
        [
            ((i / 255.0) ** inverse_gamma) * 255
            for i in range(256)
        ],
        dtype=np.uint8,
    )

    return cv2.LUT(image, table)


# =====================================================
# OpenCV Enhancement
# =====================================================

def enhance_image(image):
    """
    Apply CLAHE followed by gamma correction.

    Args:
        image (np.ndarray): RGB image.

    Returns:
        np.ndarray: Enhanced RGB image.
    """

    image = apply_clahe(image)

    image = gamma_correction(
        image,
        gamma=1.2,
    )

    return image


# =====================================================
# Batch Enhancement
# =====================================================

def enhance_batch(images):
    """
    Apply OpenCV enhancement independently to each
    image in a batch.

    Expected input:
        Batch of RGB images with values in [0, 255].

    Returns:
        np.ndarray: Enhanced float32 image batch.
    """

    enhanced_images = np.stack(
        [
            enhance_image(image)
            for image in images
        ],
        axis=0,
    )

    return enhanced_images.astype(np.float32)


# =====================================================
# TensorFlow CLAHE + Gamma Layer
# =====================================================

@tf.keras.utils.register_keras_serializable(
    package="PoultryDisease"
)
class OpenCVEnhancement(tf.keras.layers.Layer):
    """
    TensorFlow-compatible wrapper for OpenCV enhancement.

    Uses tf.numpy_function to execute CLAHE and gamma
    correction on batches of images.

    Note:
        Enhancement executes through CPU-based Python
        operations and may become a preprocessing bottleneck.
    """

    def call(self, inputs):
        enhanced = tf.numpy_function(
            func=enhance_batch,
            inp=[inputs],
            Tout=tf.float32,
        )

        enhanced.set_shape(inputs.shape)

        return enhanced

    def get_config(self):
        config = super().get_config()
        return config


# =====================================================
# Advanced Preprocessing Pipeline
# =====================================================

def get_preprocessing_pipeline():
    """
    Return the advanced preprocessing pipeline.

    CLAHE and gamma correction are always applied.

    Random augmentation is active only when the pipeline
    is called with training=True.

    Input:
        Resized RGB images with values in [0, 255].

    Returns:
        tf.keras.Sequential: Advanced preprocessing pipeline.
    """

    pipeline = tf.keras.Sequential(
        [
            OpenCVEnhancement(
                name="clahe_gamma_enhancement",
            ),

            tf.keras.layers.RandomRotation(
                factor=0.05,
                name="random_rotation",
            ),

            tf.keras.layers.RandomFlip(
                mode="horizontal",
                name="random_horizontal_flip",
            ),

            tf.keras.layers.RandomZoom(
                height_factor=0.10,
                width_factor=0.10,
                name="random_zoom",
            ),

            tf.keras.layers.RandomTranslation(
                height_factor=0.05,
                width_factor=0.05,
                name="random_translation",
            ),

            tf.keras.layers.RandomBrightness(
                factor=0.10,
                value_range=(0, 255),
                name="random_brightness",
            ),

            tf.keras.layers.RandomContrast(
                factor=0.10,
                name="random_contrast",
            ),
        ],
        name="advanced_preprocessing",
    )

    return pipeline
