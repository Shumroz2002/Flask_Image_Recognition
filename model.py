"""Model loading, image preprocessing and prediction for the hand-sign digit app."""
import os
from functools import lru_cache

import numpy as np
from keras.models import load_model
from keras.utils import img_to_array
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "digit_model.h5")
IMAGE_SIZE = (224, 224)


@lru_cache(maxsize=1)
def get_model():
    """Load the trained Keras model once and reuse it for every request."""
    return load_model(MODEL_PATH)


def preprocess_img(img_source):
    """Open an image and convert it into the array shape the model expects.

    The image is converted to RGB, resized to 224x224 and scaled to 0-1.
    Returns an array with shape (1, 224, 224, 3).
    """
    with Image.open(img_source) as image:
        rgb_image = image.convert("RGB")
        resized = rgb_image.resize(IMAGE_SIZE)
    img_array = img_to_array(resized) / 255.0
    return img_array.reshape(1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3)


def predict_result(img_array):
    """Return the predicted digit (0-9) for a preprocessed image array."""
    probabilities = get_model().predict(img_array, verbose=0)
    return int(np.argmax(probabilities[0], axis=-1))
