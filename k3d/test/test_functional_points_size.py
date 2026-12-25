"""Points keep their size against the rest of the picture, whatever the target they are drawn into."""
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import k3d

from .plot_compare import prepare

POSITIONS = np.array([[0, 0, 0], [0.7, 0.4, 0.2], [-0.6, 0.3, -0.4]], np.float32)


def _share():
    """How much of the picture the black objects cover."""
    pytest.headless.sync(hold_until_refreshed=True)
    image = Image.open(BytesIO(pytest.headless.get_screenshot(True))).convert("L")

    return float((255.0 - np.asarray(image)).mean() / 255.0)


@pytest.fixture
def scene():
    prepare()
    pytest.plot.camera_auto_fit = False
    pytest.plot.camera = [2, -3, 1.2, 0, 0, 0, 0, 0, 1]
    yield
    pytest.plot.screenshot_scale = 1.0
    pytest.plot.camera_mode = "trackball"
    pytest.headless.sync(hold_until_refreshed=True)


@pytest.mark.parametrize("renderer", ["simple", "advanced"])
@pytest.mark.parametrize("sizes", [False, True], ids=["one size", "sizes"])
@pytest.mark.parametrize("shader", ["3d", "flat", "dot"])
def test_a_screenshot_of_any_scale_shows_points_of_one_size(scene, shader, sizes, renderer):
    size = 30.0 if shader == "dot" else 0.4
    pytest.plot.renderer = renderer
    pytest.plot += k3d.points(POSITIONS, point_size=size, point_sizes=[size] * 3 if sizes else [],
                              shader=shader, color=0)
    shares = []

    for scale in (1.0, 0.5, 2.0):
        pytest.plot.screenshot_scale = scale
        shares.append(_share())

    assert shares[0] > 0.005
    np.testing.assert_allclose(shares, shares[0], rtol=0.05)


@pytest.mark.parametrize("mode", ["trackball", "volume_sides"])
def test_impostors_are_as_big_as_meshed_points(scene, mode):
    pytest.plot.camera_mode = mode
    shares = []

    for shader in ("mesh", "3d", "flat"):
        points = k3d.points(POSITIONS, point_size=0.4, shader=shader, mesh_detail=4, color=0)
        pytest.plot += points
        shares.append(_share())
        pytest.plot -= points

    np.testing.assert_allclose(shares, shares[0], rtol=0.06)


@pytest.mark.parametrize("shader", ["mesh", "3d", "flat", "dot"])
@pytest.mark.parametrize("sizes", [[0.1, 0.2, 0.05], [3.0, 0.5, 1.0]], ids=["small", "large"])
def test_the_scene_is_as_big_as_the_points_with_their_sizes(scene, shader, sizes):
    points = k3d.points(POSITIONS, point_sizes=sizes, shader=shader)
    pytest.plot += points
    pytest.headless.sync(hold_until_refreshed=True)

    box = pytest.headless.browser.execute_script(
        "var b = K3DInstance.getSceneBoundingBox(); return [b.min.x, b.max.x, b.min.y, b.max.y, b.min.z, b.max.z];")
    np.testing.assert_allclose(box, points.get_bounding_box(), atol=1e-6)
