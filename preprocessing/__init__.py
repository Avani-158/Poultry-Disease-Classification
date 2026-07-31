from preprocessing.basic import get_preprocessing_pipeline as basic

from preprocessing.enhanced import get_preprocessing_pipeline as enhanced

from preprocessing.advanced import get_preprocessing_pipeline as advanced


PIPELINES = {

    "basic": basic,

    "enhanced": enhanced,

    "advanced": advanced

}


def get_pipeline(name):

    name = name.lower()

    if name not in PIPELINES:
        raise ValueError(f"{name} pipeline not found.")

    return PIPELINES[name]()