"""Renders of the shared browser as arrays, for tests that hold one render against another."""
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from .plot_compare import prepare

CAMERA = [2, -3, 1.2, 0, 0, 0, 0, 0, 1]


def image():
    """The plot as it is now: whatever changed since the last render goes through update()."""
    pytest.headless.sync(hold_until_refreshed=True)

    return np.asarray(
        Image.open(BytesIO(pytest.headless.get_screenshot(True))).convert("RGB")
    ).astype(np.int16)


def shot(*objects, **traits):
    """These objects alone, built from scratch. Traits of the plot are prepare()'s to restore."""
    prepare()

    pytest.plot.grid_visible = False
    pytest.plot.axes_helper = 0
    pytest.plot.camera_auto_fit = False

    for name, value in traits.items():
        setattr(pytest.plot, name, value)

    for obj in objects:
        pytest.plot += obj

    pytest.plot.camera = CAMERA

    return image()


def image_at(time):
    """The plot moved to a moment of its time series, and back."""
    pytest.plot.time = time
    picture = image()
    pytest.plot.time = 0.0

    return picture


def differing(a, b, level=6):
    """Pixels further apart than `level` in any channel."""
    return int((np.abs(a - b).max(axis=2) > level).sum())


def ink(a):
    """Pixels that are not background."""
    return differing(a, np.broadcast_to(a[0, 0], a.shape))


def js(script, *args):
    return pytest.headless.browser.execute_script(script, *args)
