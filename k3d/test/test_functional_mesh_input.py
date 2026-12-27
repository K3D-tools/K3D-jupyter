"""Faulty mesh data costs that mesh what it describes, not the plot around it."""
import numpy as np
import pytest

import k3d
from k3d.colormaps import matplotlib_color_maps

from .field_probe import drawn, render
from .plot_compare import prepare

VERTICES = np.array([[-1, 0, -1], [0, 0, -1], [0, 0, 0], [-1, 0, 0]], np.float32)
INDICES = [[0, 1, 2], [0, 2, 3]]


@pytest.mark.parametrize("trait, value", [("attribute", [0.0, 1.0]), ("triangles_attribute", [1.0])])
def test_a_short_attribute_leaves_the_rest_of_the_frame(trait, value):
    healthy = render(k3d.mesh(VERTICES + [1.2, 0, 0], INDICES, color=0xFF0000, side="double"))
    faulty = k3d.mesh(VERTICES, INDICES, color=0x00FF00, side="double",
                      color_map=matplotlib_color_maps.Viridis, color_range=[0, 1])
    setattr(faulty, trait, np.array(value, np.float32))
    both = render(k3d.mesh(VERTICES + [1.2, 0, 0], INDICES, color=0xFF0000, side="double"), faulty)

    assert drawn(both) > 1.5 * drawn(healthy) > 0


def _camera(obj):
    prepare()
    pytest.plot.camera_auto_fit = True
    pytest.plot += obj
    pytest.headless.sync(hold_until_refreshed=True)

    return pytest.headless.browser.execute_script(
        "const c = K3DInstance.getWorld().camera; return c.position.toArray().concat(c.far);")


def _mesh(vertices):
    return k3d.mesh(vertices, np.arange(30).reshape(-1, 3), side="double")


POINTS = (np.random.RandomState(0).rand(30, 3) * [4, 1, 2] + [5, -3, 2]).astype(np.float32)
HEIGHTS = np.random.RandomState(1).rand(8, 8).astype(np.float32)


@pytest.mark.parametrize("live", [False, True], ids=["fresh", "live"])
@pytest.mark.parametrize("build, trait, data, hole", [
    (_mesh, "vertices", POINTS, (12,)), (k3d.surface, "heights", HEIGHTS, (3, 3)),
], ids=["mesh", "surface"])
def test_a_nan_position_leaves_the_fitted_camera(build, trait, data, hole, live):
    holed = data.copy()
    holed[hole] = np.nan
    want = _camera(build(data))

    if live:
        obj = build(data * 0.5)
        _camera(obj)
        setattr(obj, trait, holed)
        pytest.headless.sync(hold_until_refreshed=True)
        pytest.plot.camera_reset()
        got = _camera(obj)
    else:
        got = _camera(build(holed))

    assert np.isfinite(got).all()
    assert np.allclose(got, want, rtol=0.05, atol=0.05)
