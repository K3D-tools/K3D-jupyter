"""The timeout of a headless screenshot bounds the whole wait, the rendering included."""
import time

import pytest

import k3d
from k3d.headless import get_headless_driver, k3d_remote

SLOW = """
var real = K3DInstance.getScreenshot;

K3DInstance.getScreenshot = function () {
    var args = arguments;

    return new Promise(function (resolve) { setTimeout(resolve, DELAY); })
        .then(function () { return real.apply(K3DInstance, args); });
};
"""


def test_a_slow_frame_is_given_up_on_time_and_the_next_one_still_arrives():
    plot = k3d.plot(grid_visible=False, menu_visibility=False)
    plot += k3d.points([[0, 0, 0]], point_size=0.5)
    remote = k3d_remote(plot, get_headless_driver(), width=200, height=150, port=0)

    try:
        remote.sync(hold_until_refreshed=True)
        assert remote.get_screenshot()[:4] == b"\x89PNG"

        remote.browser.execute_script(SLOW.replace("DELAY", "4000"))
        started = time.monotonic()

        with pytest.raises(TimeoutError, match="not rendered within 0.5 s"):
            remote.get_screenshot(timeout=0.5)

        assert time.monotonic() - started < 2.5

        # the frame given up on is finished first, and its image is not taken for this one
        image = remote.get_screenshot(timeout=30)

        assert image[:4] == b"\x89PNG"
        assert time.monotonic() - started > 7.5
    finally:
        remote.close()


def test_without_a_timeout_a_frame_slower_than_the_session_limit_still_arrives():
    plot = k3d.plot(grid_visible=False, menu_visibility=False)
    plot += k3d.points([[0, 0, 0]], point_size=0.5)
    remote = k3d_remote(plot, get_headless_driver(), width=200, height=150, port=0)

    try:
        remote.sync(hold_until_refreshed=True)
        remote.browser.execute_script(SLOW.replace("DELAY", "3000"))
        # a path-traced frame outlasts any limit that suits a sync
        remote.refresh_timeout = 1

        assert remote.get_screenshot()[:4] == b"\x89PNG"
    finally:
        remote.close()
