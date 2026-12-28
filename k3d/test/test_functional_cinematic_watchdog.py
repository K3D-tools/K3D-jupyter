"""The cinematic watchdog: a slow tracer is left alone, a dead one is reported, a closed one is settled."""
import time

import numpy as np
import pytest

import k3d
from k3d.headless import get_headless_driver, k3d_remote

CLOCK = """
window.__skew = 0;
const real = performance.now.bind(performance);
performance.now = () => real() + window.__skew;
"""
START = """
window.__shot = null;
K3DInstance.getScreenshot(1, true).then(
    (canvas) => { window.__shot = 'ok ' + canvas.width; },
    (e) => { window.__shot = 'rejected: ' + (e && e.message); },
);
"""


@pytest.fixture(scope="module")
def page():
    plot = k3d.plot(grid_visible=False, camera_auto_fit=False, axes_helper=0, screenshot_scale=1,
                    renderer="cinematic", cinematic_samples=4, cinematic_seed=1)
    plot.camera = [2, -3, 1.2, 0.3, 0.3, 0.3, 0, 0, 1]
    plot += k3d.mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32),
                     np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], np.uint32), color=0xff8800)
    driver = get_headless_driver()
    driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {"source": CLOCK})
    remote = k3d_remote(plot, driver, width=160, height=120, port=0)
    remote.sync(hold_until_refreshed=True)

    yield driver

    remote.close()


def outcome(driver, seconds):
    end = time.time() + seconds

    while time.time() < end:
        shot = driver.execute_script("return window.__shot")

        if shot is not None:
            return shot

        time.sleep(0.5)

    return None


def warm(driver):
    """Each test may be the first on its page: the tracer exists after one frame."""
    if not driver.execute_script("return Boolean(window.__k3dSetInFlight)"):
        driver.execute_script(START)
        assert outcome(driver, 600) == "ok 160"


def test_a_compile_longer_than_the_first_sample_limit_is_not_a_failure(page):
    page.execute_script(START)
    end = time.time() + 120

    # a loaded machine takes its time to reach the compile
    while time.time() < end and not page.execute_script("return Boolean(window.__k3dBackendState)"):
        time.sleep(0.2)

    assert page.execute_script("return __k3dBackendState().kernelsCompiling"), "the kernels were built already"
    page.execute_script("window.__skew = 400000")

    assert outcome(page, 600) == "ok 160"


def test_a_tracer_that_finishes_no_round_is_reported(page):
    warm(page)
    page.execute_script("__k3dSetInFlight(0);" + START)
    time.sleep(3)
    assert page.execute_script("return window.__shot") is None
    page.execute_script("window.__skew += 130000")

    assert "stopped advancing" in (outcome(page, 20) or "still waiting")

    page.execute_script("__k3dSetInFlight(3);" + START)
    assert outcome(page, 300) == "ok 160", "the plot is of no use after the report"


def test_closing_the_renderer_settles_the_frame_being_traced(page):
    warm(page)
    page.execute_script("__k3dSetInFlight(0);" + START)
    time.sleep(3)
    page.execute_script("K3DInstance.getWorld().renderer.onDeviceLost({ message: 'test' })")

    assert "rejected" in (outcome(page, 20) or "still waiting")
