"""A color_range time series colours every moment as the same range given on its own."""
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import k3d

from .plot_compare import prepare

VERTICES = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)
INDICES = [[0, 1, 2], [0, 2, 3]]
FIELD = np.random.default_rng(0).random((2, 8, 8)).astype(np.float32) * 100
VALUES = np.array([0, 30, 60, 100], np.float32)
KEYFRAMES = {"0": [0.0, 50.0], "1": [0.0, 200.0]}

OBJECTS = {
    "mesh": lambda **kw: k3d.mesh(VERTICES, INDICES, attribute=VALUES, **kw),
    "mesh_triangles": lambda **kw: k3d.mesh(VERTICES, INDICES, triangles_attribute=[20, 90], **kw),
    "surface": lambda **kw: k3d.surface(FIELD[0] / 100, attribute=FIELD[1], **kw),
}


def _render(obj, time):
    prepare()

    pytest.plot.grid_visible = False
    pytest.plot.colorbar_object_id = -1
    pytest.plot += obj
    pytest.plot.camera = [0.5, 0.4, 2.5, 0.5, 0.5, 0.0, 0.0, 1.0, 0.0]
    pytest.headless.sync(hold_until_refreshed=True)
    # moved after the object is there, so the change goes through its update()
    pytest.plot.time = time
    pytest.headless.sync(hold_until_refreshed=True)

    image = Image.open(BytesIO(pytest.headless.get_screenshot(True))).convert("RGB")
    pytest.plot.time = 0.0

    return np.asarray(image).astype(np.int16)


@pytest.mark.parametrize("attribute_series", [False, True], ids=["range", "range_and_attribute"])
@pytest.mark.parametrize("name", list(OBJECTS))
def test_each_moment_matches_the_single_range(name, attribute_series):
    if attribute_series and name == "mesh_triangles":
        pytest.skip("the per-vertex path is the one that takes an attribute in update()")

    for time, color_range in ((0.5, [0.0, 125.0]), (1.0, [0.0, 200.0])):
        series = OBJECTS[name](color_range=[0.0, 50.0])
        # assigned rather than passed, which every version of the factories accepts
        series.color_range = KEYFRAMES

        if attribute_series:
            series.attribute = {"0": series.attribute, "1": series.attribute}

        moment = _render(series, time)
        single = _render(OBJECTS[name](color_range=color_range), 0.0)

        assert (single.min(axis=2) < 250).sum() > 1000
        assert np.abs(moment - single).max() <= 2
