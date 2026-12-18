"""Tests for the Flask routes."""
import io
from unittest.mock import patch

from PIL import Image


def make_image_bytes(size=(50, 50), mode="RGB", fmt="PNG"):
    """Create a small in-memory image file for uploads."""
    buffer = io.BytesIO()
    Image.new(mode, size, color=0).save(buffer, format=fmt)
    buffer.seek(0)
    return buffer


def test_home_page_loads(client):
    """The home page opens and shows the upload form."""
    response = client.get("/")
    assert response.status_code == 200
    assert b"Hand Sign Digit Language Detection" in response.data
    assert b'name="file"' in response.data


def test_valid_image_returns_prediction(client):
    """A valid image returns the predicted digit (model mocked for speed)."""
    with patch("app.predict_result", return_value=7) as fake_predict:
        response = client.post(
            "/prediction",
            data={"file": (make_image_bytes(), "hand.png")},
            content_type="multipart/form-data",
        )
    assert response.status_code == 200
    assert b"7" in response.data
    fake_predict.assert_called_once()


def test_real_image_end_to_end(client, sample_image_path):
    """A real hand-sign image of 3 is predicted as 3 by the real model."""
    with open(sample_image_path, "rb") as image_file:
        response = client.post(
            "/prediction",
            data={"file": (image_file, "sign3.jpeg")},
            content_type="multipart/form-data",
        )
    assert response.status_code == 200
    assert b">3</h2>" in response.data


def test_missing_file_returns_error(client):
    """A request with no file shows an error instead of crashing."""
    response = client.post("/prediction", data={}, content_type="multipart/form-data")
    assert response.status_code == 400
    assert b"No file was uploaded." in response.data


def test_empty_filename_returns_error(client):
    """Submitting the form without choosing a file is rejected."""
    response = client.post(
        "/prediction",
        data={"file": (io.BytesIO(b""), "")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert b"No file was uploaded." in response.data


def test_text_file_is_rejected(client):
    """A text file is not an image, so an error is shown."""
    response = client.post(
        "/prediction",
        data={"file": (io.BytesIO(b"this is not an image"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert response.status_code == 400
    assert b"File cannot be processed." in response.data


def test_get_request_to_prediction_not_allowed(client):
    """The prediction route only accepts POST requests."""
    response = client.get("/prediction")
    assert response.status_code == 405
