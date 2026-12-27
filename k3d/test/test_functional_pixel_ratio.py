"""The interactive view is drawn at the resolution of the display, with or without minimum_fps."""
import time

import numpy as np
import pytest

import k3d

from .plot_compare import prepare

RATIO = "return K3DInstance.getWorld().renderer.getPixelRatio();"
BUFFER = ("var c = K3DInstance.getWorld().renderer.domElement;"
          " return [c.width / c.clientWidth, c.height / c.clientHeight];")


def _display(ratio):
    pytest.headless.browser.execute_script(
        "Object.defineProperty(window, 'devicePixelRatio', {value: arguments[0], configurable: true});", ratio)


def _settled(expected):
    deadline = time.time() + 20
    while time.time() < deadline:
        ratio = pytest.headless.browser.execute_script(RATIO)
        if abs(ratio - expected) < 1e-6:
            break
        time.sleep(0.1)
    return ratio


@pytest.fixture
def display():
    prepare()
    pytest.plot += k3d.points(np.array([[0, 0, 0], [1, 1, 1]], np.float32), point_size=0.4)
    pytest.headless.sync(hold_until_refreshed=True)
    yield _display
    _display(1)
    pytest.plot.minimum_fps = -1
    pytest.headless.sync(hold_until_refreshed=True)
    assert _settled(1) == 1


@pytest.mark.parametrize("ratio, drawn", [(1.5, 1.5), (2, 2), (3, 2), (0.5, 1)])
def test_the_view_follows_the_display_without_minimum_fps(display, ratio, drawn):
    display(ratio)

    assert _settled(drawn) == drawn
    np.testing.assert_allclose(pytest.headless.browser.execute_script(BUFFER), drawn, rtol=0.01)


def test_a_screenshot_does_not_depend_on_the_display(display):
    before = pytest.headless.get_screenshot(True)
    display(2)
    assert _settled(2) == 2

    assert pytest.headless.get_screenshot(True) == before
