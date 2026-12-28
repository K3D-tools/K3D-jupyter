"""A question the page cannot answer is answered all the same: Python hears why, nothing waits
for good, and the next question is answered as ever.
"""
import numpy as np
import pytest

import k3d


def triangle():
    return k3d.mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], np.float32), [[0, 1, 2]], side="double")


def impossible(bridge):
    """A plot whose page cannot make a screenshot: the path tracer needs WebGPU."""
    plot = bridge.plot(triangle(), backend="webgl2", renderer="cinematic")
    bridge.show(plot)

    return plot


def test_a_generator_hears_of_the_screenshot_the_page_could_not_make(bridge):
    plot = impossible(bridge)
    heard = []

    @plot.yield_screenshots
    def frames():
        plot.fetch_screenshot(only_canvas=True)

        try:
            yield
        except RuntimeError as error:
            heard.append(str(error))

        plot.renderer = "simple"
        plot.fetch_screenshot(only_canvas=True)
        heard.append((yield))

    frames()
    bridge.pump(until=lambda: len(heard) == 2, timeout=30)

    assert "could not make the screenshot" in heard[0] and "cinematic" in heard[0]
    assert heard[1][:4] == b"\x89PNG"
    assert plot._open_requests == {}
    assert plot._failure_listeners == {"screenshot": []}


def test_a_generator_that_does_not_catch_it_ends(bridge, caplog):
    plot = impossible(bridge)

    @plot.yield_screenshots(format="jpeg")
    def frames():
        plot.fetch_screenshot(only_canvas=True)
        yield

    frames()

    bridge.pump(until=lambda: plot._failure_listeners == {"screenshot": []}, timeout=30)

    # raised where the answer came in: ipywidgets shows the traceback there
    assert "could not make the screenshot" in caplog.text
    assert plot._open_requests == {}
    assert plot._screenshot_encoding == ("png", None)


def test_a_failed_screenshot_nobody_waits_for_is_a_warning(bridge):
    plot = impossible(bridge)
    plot.fetch_screenshot()

    with pytest.warns(RuntimeWarning, match="could not make the screenshot"):
        bridge.pump(until=lambda: plot._open_requests == {}, timeout=30)

    assert plot.screenshot == ""

    plot.renderer = "simple"
    plot.fetch_screenshot()
    bridge.pump(until=lambda: plot.screenshot != "", timeout=30)
    assert plot._open_requests == {}
