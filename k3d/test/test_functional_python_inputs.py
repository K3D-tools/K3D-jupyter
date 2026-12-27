"""Values the browser used to receive raw draw the same as their plain counterparts."""
import warnings
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import k3d
from k3d.platonic import Cube

from .plot_compare import prepare

z, y, x = np.mgrid[-1:1:16j, -1:1:16j, -1:1:16j]
FIELD = np.clip(1 - np.sqrt(x * x + y * y + z * z), 0, 1) * 100 + x * 20 + 20
RGB = np.stack([FIELD, FIELD[::-1], 120 - FIELD], axis=3).clip(0, 255).astype(np.uint8)
CUBE = Cube([0, 0, 0], 0.4)
MATRICES = {0: np.eye(4), 1: np.diag([1.5, 0.5, 1, 1]), 2: np.eye(4)}


def _mesh(**kwargs):
    return k3d.mesh(CUBE.vertices, CUBE.indices, **kwargs)


def _image():
    pytest.headless.sync(hold_until_refreshed=True)
    image = Image.open(BytesIO(pytest.headless.get_screenshot(True))).convert("RGB")

    return np.asarray(image).astype(np.int16)


def _render(obj, time=0.0, edit=None):
    prepare()

    pytest.plot.grid_visible = False
    pytest.plot.colorbar_object_id = -1
    pytest.plot += obj
    pytest.plot.camera = [1.2, -1.6, 0.8, 0, 0, 0, 0, 0, 1]
    pytest.headless.sync(hold_until_refreshed=True)

    if edit is not None:
        edit(obj)
    if time:
        pytest.plot.time = time

    image = _image()
    pytest.plot.time = 0.0

    return image


def _assert_same(a, b):
    assert (b.min(axis=2) < 250).sum() > 1000
    # the ray march jitters by a few levels between renders
    assert (np.abs(a - b).max(axis=2) > 12).mean() < 2e-3


@pytest.mark.parametrize("dtype", ["u1", "i1", "u2"])
@pytest.mark.parametrize("factory", [k3d.volume, k3d.mip])
def test_integer_volume_keyframes_draw_like_the_plain_volume(factory, dtype):
    data = FIELD.astype(dtype)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _assert_same(_render(factory({0: data, 1: data})), _render(factory(data)))


def test_rgb_volume_keyframes_draw_like_the_plain_volume():
    _assert_same(_render(k3d.volume({0: RGB, 1: RGB})), _render(k3d.volume(RGB)))


def test_slice_planes_given_as_an_array():
    planes = [[1.0, 0.0, 0.0, 0.0]]

    assert np.abs(_render(_mesh(slice_planes=np.array(planes))) - _render(_mesh(slice_planes=planes))).max() <= 2


def test_an_attribute_set_live_is_coloured_like_a_fresh_one():
    attribute = CUBE.vertices[:, 0].copy()
    live = _render(_mesh(), edit=lambda obj: setattr(obj, "attribute", attribute))

    assert np.abs(live - _render(_mesh(attribute=attribute))).max() <= 2


def test_a_model_matrix_series_through_the_factory():
    moved = _render(_mesh(model_matrix=MATRICES, rotation=[0.5, 0, 0, 1]), time=1.0)

    assert np.abs(moved - _render(_mesh(model_matrix=MATRICES[1], rotation=[0.5, 0, 0, 1]))).max() <= 2
