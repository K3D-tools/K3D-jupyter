"""Renders shared by the functional tests of meshes and fields: one fixed scene, read back."""
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from .plot_compare import prepare

TOP = [0, 0, 3, 0, 0, 0, 0, 1, 0]
SLANTED = [1.5, -2.5, 2.0, 0, 0, 0, 0, 0, 1]


def capture():
    pytest.headless.sync(hold_until_refreshed=True)
    image = Image.open(BytesIO(pytest.headless.get_screenshot(True))).convert("RGB")

    return np.asarray(image).astype(np.int16)


def render(*objects, camera=SLANTED, lighting=1.5, **parameters):
    """The objects in an empty plot, built from scratch. prepare() restores what is set here."""
    prepare()

    pytest.plot.grid_visible = False
    pytest.plot.axes_helper = 0
    pytest.plot.camera_auto_fit = False
    # a fixed box, so the depth range does not follow the object under test
    pytest.plot.grid_auto_fit = False
    pytest.plot.grid = [-2, -2, -2, 2, 2, 2]
    pytest.plot.colorbar_object_id = 0
    pytest.plot.lighting = lighting
    pytest.plot.camera = camera

    for name, value in parameters.items():
        setattr(pytest.plot, name, value)

    for obj in objects:
        pytest.plot += obj

    return capture()


def pixel(image, x, y):
    """The colour at a point of the z = 0 plane seen from TOP."""
    height, width = image.shape[:2]
    scale = height / 2 / np.tan(np.radians(pytest.plot.camera_fov / 2)) / TOP[2]

    return image[int(height / 2 - y * scale), int(width / 2 + x * scale)]


def drawn(image):
    """Pixels that are not background."""
    return int((np.abs(image - image[0, 0]).max(axis=2) > 6).sum())


def differing(a, b, tolerance=8):
    return int((np.abs(a - b).max(axis=2) > tolerance).sum())
