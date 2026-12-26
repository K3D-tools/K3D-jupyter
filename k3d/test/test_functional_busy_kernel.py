"""What a cell does in one go: the page answers while the kernel is busy, and is read after the cell."""
import time

import numpy as np

import k3d

CLOUD = np.random.default_rng(0).random((50, 3)).astype(np.float32)
CAMERA = "return plot(arguments[0]).getWorld().controls.getCameraArray();"


def orbit(angle):
    # so far from its target a position comes out of the controls rounded: not equal to the one set
    return [4 * np.sin(angle), 4 * np.cos(angle), 0.1, 0.5, 0.5, -1000.3, 0, 1, 0]


def push(bridge):
    """The page hears the kernel, and the kernel not yet the page."""
    bridge.js("push(arguments[0])", bridge.take())


def test_the_last_camera_of_a_loop_stays(bridge):
    plot = bridge.plot(k3d.points(CLOUD, point_size=0.1))
    bridge.show(plot)

    for steps, pause in ((12, 0.03), (12, 0.1), (5, 0.25)):
        bridge.sent.clear()
        for i in range(steps):
            plot.camera = orbit(0.05 * i)
            push(bridge)
            time.sleep(pause)
        bridge.pump(quiet=0.6)

        # an answer sent along the way is read after the loop, and undoes its end
        assert [state for _, state in bridge.sent if "camera" in state.get("state", {})] == []
        np.testing.assert_allclose(plot.camera, orbit(0.05 * (steps - 1)))
        np.testing.assert_allclose(bridge.js(CAMERA, "view"), plot.camera, atol=1e-3)


def moving():
    return k3d.points({t: CLOUD + t for t in range(11)}, point_size=0.1)


def test_the_time_set_after_a_stop_stays(bridge):
    plot = bridge.plot(moving())
    bridge.show(plot)

    for wanted in (5.0, 2.0):
        plot.start_auto_play()
        push(bridge)
        time.sleep(0.7)
        plot.stop_auto_play()
        plot.time = wanted
        push(bridge)
        bridge.pump()

        assert plot.time == wanted
        assert bridge.js("return plot('view').parameters.time") == wanted
        assert not plot._auto_play


def test_a_stop_leaves_the_kernel_with_the_time_of_the_page(bridge):
    plot = bridge.plot(moving())
    bridge.show(plot)
    plot.start_auto_play()
    push(bridge)
    time.sleep(0.7)
    plot.stop_auto_play()
    push(bridge)
    bridge.pump()

    assert plot.time > 0.2
    assert plot.time == bridge.js("return plot('view').parameters.time")


def test_a_slider_still_sets_the_time(bridge):
    plot = bridge.plot(moving())
    bridge.show(plot)
    plot.time = 3.0
    bridge.pump()
    bridge.js("plot('view').GUI.controls.controllersMap.time.setValue(7)")
    bridge.pump()

    assert plot.time == 7


def test_a_folded_output_comes_back_alive(bridge):
    cloud = k3d.points(CLOUD, point_size=0.1, color=0xFF0000)
    plot = bridge.plot(cloud)
    bridge.show(plot)
    size = bridge.image().shape
    bridge.js("views.view.el.remove()")
    time.sleep(0.5)

    cloud.color = 0x00FF00
    plot.fetch_screenshot()
    bridge.pump(until=lambda: plot.screenshot)
    assert bridge.image().shape == size

    bridge.js("document.body.appendChild(views.view.el)")
    time.sleep(0.3)
    back = bridge.image()
    fresh = bridge.plot(k3d.points(CLOUD, point_size=0.1, color=0x00FF00))
    bridge.show(fresh, "fresh")

    np.testing.assert_array_equal(back, bridge.image("fresh"))
    assert bridge.errors() == []
