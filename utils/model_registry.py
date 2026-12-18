
"""
=========================================================
Model Registry
---------------------------------------------------------
Project : Comparative Analysis of Deep Learning Models

Responsibilities:
- Register all supported model architectures
- Validate model names and registry configuration
- Build models using a consistent interface
- Validate constructed Keras models
- Verify output dimensions against the requested classes
=========================================================
"""

import tensorflow as tf

from config import MODEL_NAMES

from models.cnn import build_model as cnn
from models.lenet import build_model as lenet
from models.alexnet import build_model as alexnet
from models.googlenet import build_model as googlenet
from models.vgg16 import build_model as vgg16
from models.inceptionv3 import build_model as inceptionv3
from models.resnet50 import build_model as resnet50
from models.densenet121 import build_model as densenet121
from models.mobilenetv2 import build_model as mobilenetv2
from models.efficientnetb0 import build_model as efficientnetb0


# =========================================================
# Model Registry
# =========================================================

MODELS = {
    "cnn": cnn,
    "lenet": lenet,
    "alexnet": alexnet,
    "googlenet": googlenet,
    "vgg16": vgg16,
    "inceptionv3": inceptionv3,
    "resnet50": resnet50,
    "densenet121": densenet121,
    "mobilenetv2": mobilenetv2,
    "efficientnetb0": efficientnetb0,
}


# =========================================================
# Registry Validation
# =========================================================

def validate_model_registry():
    """
    Verify that the model registry matches config.MODEL_NAMES.

    Checks:
    - Configured names are valid strings.
    - Configured names are unique.
    - Registry keys match configured names.
    - Every registered builder is callable.
    """

    if not isinstance(MODEL_NAMES, (list, tuple)):
        raise TypeError(
            "config.MODEL_NAMES must be a list or tuple."
        )

    for model_name in MODEL_NAMES:

        if not isinstance(model_name, str):
            raise TypeError(
                "Every configured model name must be a string."
            )

        if not model_name.strip():
            raise ValueError(
                "Configured model names cannot be empty."
            )

        if model_name != model_name.strip().lower():
            raise ValueError(
                f"Model name '{model_name}' must be lowercase "
                "and contain no surrounding whitespace."
            )

    if len(MODEL_NAMES) != len(set(MODEL_NAMES)):
        raise ValueError(
            "config.MODEL_NAMES contains duplicate model names."
        )

    configured_models = set(MODEL_NAMES)
    registered_models = set(MODELS.keys())

    missing_models = configured_models - registered_models
    unexpected_models = registered_models - configured_models

    if missing_models or unexpected_models:
        raise ValueError(
            "Model registry does not match config.MODEL_NAMES.\n"
            f"Missing models: {sorted(missing_models)}\n"
            f"Unexpected models: {sorted(unexpected_models)}"
        )

    for model_name, builder in MODELS.items():

        if not isinstance(model_name, str):
            raise TypeError(
                "Every registry key must be a string."
            )

        if not callable(builder):
            raise TypeError(
                f"Model builder for '{model_name}' is not callable."
            )

    return True


# =========================================================
# Model Configuration Validation
# =========================================================

def _validate_model_configuration(model_name, num_classes):
    """Validate model name and requested output class count."""

    if not isinstance(model_name, str):
        raise TypeError(
            "model_name must be a string."
        )

    model_name = model_name.strip().lower()

    if not model_name:
        raise ValueError(
            "model_name cannot be empty."
        )

    if model_name not in MODELS:

        available_models = ", ".join(
            sorted(MODELS.keys())
        )

        raise ValueError(
            f"Unknown model: '{model_name}'.\n"
            f"Available models: {available_models}"
        )

    if isinstance(num_classes, bool) or not isinstance(
        num_classes, int
    ):
        raise TypeError(
            "num_classes must be a positive integer."
        )

    if num_classes <= 0:
        raise ValueError(
            "num_classes must be greater than zero."
        )

    return model_name


# =========================================================
# Constructed Model Validation
# =========================================================

def _validate_built_model(model, model_name, num_classes):
    """
    Validate the constructed Keras model.

    Checks:
    - The builder returned a Keras Model.
    - The model has a single output.
    - The output dimension matches num_classes.
    """

    if model is None:
        raise RuntimeError(
            f"Model builder '{model_name}' returned None."
        )

    if not isinstance(model, tf.keras.Model):
        raise TypeError(
            f"Model builder '{model_name}' must return a "
            "tf.keras.Model instance."
        )

    output_shape = model.output_shape

    if isinstance(output_shape, list):
        raise ValueError(
            f"Model '{model_name}' has multiple outputs. "
            "This project expects a single classification output."
        )

    if not output_shape:
        raise ValueError(
            f"Model '{model_name}' has an invalid output shape."
        )

    output_classes = output_shape[-1]

    if output_classes != num_classes:
        raise ValueError(
            f"Model '{model_name}' has {output_classes} output "
            f"units, but {num_classes} were requested."
        )

    return model


# =========================================================
# Get Model
# =========================================================

def get_model(model_name, num_classes):
    """
    Build and return a validated classification model.

    Parameters
    ----------
    model_name : str
        Name of the registered architecture.

    num_classes : int
        Number of output classes.

    Returns
    -------
    tensorflow.keras.Model
        Constructed and validated classification model.
    """

    model_name = _validate_model_configuration(
        model_name,
        num_classes,
    )

    builder = MODELS[model_name]

    model = builder(num_classes)

    model = _validate_built_model(
        model,
        model_name,
        num_classes,
    )

    return model


# =========================================================
# Validate Registry on Import
# =========================================================

validate_model_registry()
