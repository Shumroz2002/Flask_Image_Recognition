"""Shared pytest fixtures."""
import os
import sys

import pytest

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from app import app  # pylint: disable=wrong-import-position


@pytest.fixture(name="client")
def fixture_client():
    """Flask test client for sending requests to the app."""
    app.config["TESTING"] = True
    with app.test_client() as test_client:
        yield test_client


@pytest.fixture(name="sample_image_path")
def fixture_sample_image_path():
    """Path to a real hand-sign image of the digit 3."""
    return os.path.join(ROOT_DIR, "test_images", "3", "Sign 3 (122).jpeg")
