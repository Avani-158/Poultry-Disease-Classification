"""
=========================================================
Model Registry
=========================================================
"""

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

    "efficientnetb0": efficientnetb0

}


def get_model(model_name, num_classes):

    model_name = model_name.lower()

    if model_name not in MODELS:
        raise ValueError(f"{model_name} not found.")

    return MODELS[model_name](num_classes)