"""What a cell does in one go: the page answers while the kernel is busy, and is read after the cell."""
import time

import numpy as np
import pytest

import k3d

CLOUD = np.random.default_rng(0).random((50, 3)).astype(np.float32)
CLOSE = [2.0, -3.0, 1.2, 0, 0, 0, 0, 0, 1]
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

    # Python still holds 0 when 0 is set: no change there, but one for the page
    for wanted in (0.0, 5.0, 2.0):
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


def test_a_camera_set_after_a_reset_or_a_drag_stays(bridge):
    plot = bridge.plot(k3d.points(CLOUD, point_size=0.1))
    bridge.show(plot)
    wanted = [5.0, 1.0, 2.0, 0.5, 0.5, 0.5, 0.0, 0.0, 1.0]

    # the second time Python already has this camera, and only the page does not
    for _ in range(2):
        plot.camera_reset()
        push(bridge)
        time.sleep(0.4)
        plot.camera = wanted
        bridge.pump(quiet=0.6)

        assert list(plot.camera) == wanted
        np.testing.assert_allclose(bridge.js(CAMERA, "view"), wanted, atol=1e-6)


def test_the_kernel_learns_a_camera_the_page_corrects_or_changes(bridge):
    plot = bridge.plot(k3d.points(CLOUD, point_size=0.1), camera_up_axis="z")
    bridge.show(plot)
    plot.camera = [3.0, 0.5, 0.5, 0.5, 0.5, 0.5, 0.0, 1.0, 0.0]
    bridge.pump(quiet=0.6)
    np.testing.assert_allclose(plot.camera, bridge.js(CAMERA, "view"), atol=1e-6)
    np.testing.assert_allclose(plot.camera[6:], [0, 0, 1], atol=1e-6)

    before = list(plot.camera)
    plot.camera_reset()
    bridge.pump(quiet=0.6)
    assert list(plot.camera) != before
    np.testing.assert_allclose(plot.camera, bridge.js(CAMERA, "view"), atol=1e-6)


def test_an_observer_that_snaps_the_time_hears_the_whole_drag(bridge):
    plot = bridge.plot(moving())
    bridge.show(plot)
    plot.observe(lambda change: setattr(plot, "time", float(round(change.new))), "time")

    for value in (3.2, 5.3, 7.4):
        bridge.js("plot('view').GUI.controls.controllersMap.time.setValue(arguments[0])", value)
    bridge.pump()

    assert plot.time == 7.0
    assert bridge.js("return plot('view').parameters.time") == 7.0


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


def test_a_stop_with_nothing_playing_keeps_the_time_just_picked(bridge):
    plot = bridge.plot(moving())
    bridge.show(plot)

    for python_after, wanted in ((None, 3.0), (5.0, 5.0)):
        bridge.js("plot('view').GUI.controls.controllersMap.time.setValue(3)")
        plot.stop_auto_play()

        if python_after is not None:
            plot.time = python_after

        push(bridge)
        bridge.pump()

        assert plot.time == wanted
        assert bridge.js("return plot('view').parameters.time") == wanted


def test_a_late_tick_after_an_observer_leaves_page_and_kernel_together(bridge):
    plot = bridge.plot(moving())
    bridge.show(plot)
    far = [4.0, 4.0, 4.0, 0, 0, 0, 0, 0, 1]

    def jump(change):
        if change.new == 3.0:
            plot.time = 8.0
            plot.camera = far

    plot.observe(jump, "time")
    slide = "plot('view').GUI.controls.controllersMap.time.setValue(arguments[0])"
    camera_rev, camera_fix = plot._camera_rev, plot._camera_fix

    for value in (3, 3.1):
        bridge.js(slide, value)

    bridge.pump()
    plot.set_state({"camera": CLOSE, "_camera_answer": [camera_rev, CLOSE, camera_fix]})

    assert plot.time == pytest.approx(3.1)
    assert bridge.js("return plot('view').parameters.time") == pytest.approx(3.1)
    assert list(plot.camera) == far


def test_a_time_set_before_the_camera_animation_is_taken_up(bridge):
    plot = bridge.plot(k3d.points(CLOUD, point_size=0.1))
    bridge.show(plot)
    plot.time = 5.0
    bridge.pump()
    plot.camera_animation = {0: CLOSE, 10: [*CLOSE[:2], 3.0, *CLOSE[3:]]}
    bridge.pump()

    assert bridge.js("return plot('view').parameters.time") == 5.0
    assert plot.time == 5.0
