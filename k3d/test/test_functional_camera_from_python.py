"""What a camera set from Python has to carry along: texts in view, its animation, the scene itself."""
import numpy as np
import pytest

import k3d

from .plot_compare import prepare

HIDDEN = """
return K3DInstance.getWorld().ObjectsById[arguments[0]].domElements
    .filter(function (e) { return e.style.transform.indexOf('-1000') !== -1; }).length;
"""
POSITION = "return K3DInstance.getWorld().camera.position.toArray();"
AHEAD = """
var world = K3DInstance.getWorld(), THREE = world.camera.position.constructor;
var view = world.camera.getWorldDirection(new THREE());

return view.dot(world.controls.target.clone().sub(world.camera.position).normalize());
"""
FIRST = [3.0, -3.0, 1.0, 0, 0, 0, 0, 0, 1]
SECOND = [0.0, -5.0, 2.0, 0, 0, 0, 0, 0, 1]


def _sync():
    pytest.headless.sync(hold_until_refreshed=True)
    pytest.headless.get_screenshot(True)


@pytest.fixture
def scene():
    prepare()
    pytest.plot.camera_auto_fit = False
    yield
    pytest.plot.camera_animation = []
    pytest.plot.time = 0.0
    pytest.plot.camera_mode = "trackball"
    pytest.headless.sync(hold_until_refreshed=True)


@pytest.mark.parametrize("make", [k3d.text, k3d.label], ids=["text", "label"])
def test_texts_in_view_stay_on_screen(scene, make):
    rnd = np.random.RandomState(1)
    text = make(["a", "b", "c"], position=rnd.uniform(-0.5, 0.5, (3, 3)).astype(np.float32))
    pytest.plot += text

    for _ in range(6):
        # from any side, so that the view before says nothing of the one after
        side = rnd.normal(size=3)
        pytest.plot.camera = [*(4 * side / np.linalg.norm(side)), 0, 0, 0, 0, 0, 1]
        _sync()

        assert pytest.headless.browser.execute_script(HIDDEN, text.id) == 0


def test_an_animation_set_live_moves_the_camera_at_once(scene):
    pytest.plot += k3d.points([0, 0, 0], point_size=0.5)
    pytest.plot.camera = [2, -3, 1.2, 0, 0, 0, 0, 0, 1]
    _sync()

    pytest.plot.camera_animation = {"0": FIRST, "1": SECOND}
    _sync()
    np.testing.assert_allclose(pytest.headless.browser.execute_script(POSITION), FIRST[:3], atol=1e-5)

    pytest.plot.camera_animation = {"0": SECOND, "1": FIRST}
    _sync()
    np.testing.assert_allclose(pytest.headless.browser.execute_script(POSITION), SECOND[:3], atol=1e-5)


@pytest.mark.parametrize("mode", ["slice_viewer", "volume_sides"])
def test_a_slice_mode_without_a_slice_looks_at_the_scene(scene, mode):
    pytest.plot += k3d.points([0, 0, 0], point_size=0.5)
    pytest.plot.camera_mode = mode
    pytest.plot.camera = [0, -4, 1, 0, 0, 0, 0, 0, 1]
    _sync()
    pytest.plot.camera = [-4, 0, 1, 0, 0, 0, 0, 0, 1]
    _sync()

    assert pytest.headless.browser.execute_script(AHEAD) > 0.9999
