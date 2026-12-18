"""Tests for image preprocessing and prediction."""
import io
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image, UnidentifiedImageError

import model


def image_file(size, mode):
    """Create an in-memory PNG image."""
    buffer = io.BytesIO()
    Image.new(mode, size).save(buffer, format="PNG")
    buffer.seek(0)
    return buffer


def test_preprocess_real_image_shape_and_range(sample_image_path):
    """A real image becomes a (1, 224, 224, 3) array scaled to 0-1."""
    result = model.preprocess_img(sample_image_path)
    assert result.shape == (1, 224, 224, 3)
    assert result.min() >= 0.0
    assert result.max() <= 1.0


@pytest.mark.parametrize("mode", ["RGBA", "L"])
def test_preprocess_converts_to_rgb(mode):
    """Transparent (RGBA) and grayscale (L) images still get 3 channels."""
    result = model.preprocess_img(image_file((100, 80), mode))
    assert result.shape == (1, 224, 224, 3)


def test_preprocess_tiny_image_is_resized():
    """A 1x1 image is resized to the model input size."""
    result = model.preprocess_img(image_file((1, 1), "RGB"))
    assert result.shape == (1, 224, 224, 3)


def test_preprocess_invalid_bytes_raises():
    """Bytes that are not an image raise UnidentifiedImageError."""
    with pytest.raises(UnidentifiedImageError):
        model.preprocess_img(io.BytesIO(b"not an image"))


def test_preprocess_missing_file_raises():
    """A path that does not exist raises FileNotFoundError."""
    with pytest.raises(FileNotFoundError):
        model.preprocess_img("does/not/exist.jpeg")


def test_predict_result_returns_highest_class():
    """predict_result returns the index of the highest probability."""
    fake_model = MagicMock()
    fake_model.predict.return_value = np.array([[0.01, 0.02, 0.9] + [0.01] * 7])
    with patch("model.get_model", return_value=fake_model):
        result = model.predict_result(np.zeros((1, 224, 224, 3)))
    assert result == 2
    assert isinstance(result, int)
