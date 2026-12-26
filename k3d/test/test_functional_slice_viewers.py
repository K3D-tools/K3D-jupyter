"""The slice viewer and the volume sides: the slices they move, the levels, the masks they section
and hand back.
"""
import time

import numpy as np
import pytest

import k3d

from .widget_bridge import CAMERA

VOLUME = np.random.default_rng(0).random((10, 11, 12), np.float32)
SLICE = {"color_map": k3d.matplotlib_color_maps.Viridis, "color_range": [0, 1]}
VIEWERS = pytest.mark.parametrize("mode", ["slice_viewer", "volume_sides"])


def triangle(**kwargs):
    return k3d.mesh(np.array([[-1, 0, -1], [1, 0, -1], [0, 0, 1]], np.float32), [[0, 1, 2]],
                    side="double", **kwargs)


def is_cut(bridge, obj, name="view"):
    return bridge.js("return plot(arguments[0]).getWorld().sections.has(arguments[1])", name, obj.id)


def drag(bridge, start, end, steps=6):
    left, top = bridge.js("var r = views.view.el.getBoundingClientRect(); return [r.left, r.top]")

    def send(kind, x, y, buttons):
        bridge.browser.execute_cdp_cmd("Input.dispatchMouseEvent", {
            "type": kind, "x": left + x, "y": top + y, "button": "left", "buttons": buttons,
            "clickCount": 1, "pointerType": "mouse",
        })
        time.sleep(0.05)

    send("mousePressed", *start, 1)
    for i in range(1, steps + 1):
        send("mouseMoved", *(a + (b - a) * i / steps for a, b in zip(start, end, strict=True)), 1)
    send("mouseReleased", *end, 0)
    bridge.pump()


@VIEWERS
@pytest.mark.parametrize("released", [True, False], ids=["released", "kept"])
def test_a_mask_of_the_slice_viewer_comes_back_as_it_was(bridge, mode, released):
    mesh = triangle(color=0xFF0000)
    cut = k3d.volume_slice(VOLUME, slice_x=5, slice_y=5, slice_z=5, **SLICE)
    plot = bridge.plot(cut, mesh, colorbar_object_id=0)
    bridge.show(plot)
    before = bridge.image()

    plot.slice_viewer_mask_object_ids = [mesh.id]
    plot.camera_mode = mode
    bridge.pump()
    cut.slice_z = 6
    bridge.image()
    assert is_cut(bridge, mesh)
    assert bridge.json(mesh, "slice_planes") == []
    cut.slice_z = 5
    bridge.image()

    if released:
        plot.slice_viewer_mask_object_ids = []
        bridge.pump()
        assert [bridge.json(mesh, "opacity"), bridge.json(mesh, "slice_planes")] == [1, []]

    plot.camera_mode = "trackball"
    bridge.pump()
    plot.camera = CAMERA
    bridge.pump()

    assert [bridge.json(mesh, "opacity"), bridge.json(mesh, "slice_planes")] == [1, []]
    np.testing.assert_array_equal(bridge.image(), before)
    assert [mesh.opacity, mesh.slice_planes] == [1, []]


@VIEWERS
def test_a_mask_edited_in_the_slice_viewer_keeps_the_edit(bridge, mode):
    mesh = triangle()
    plot = bridge.plot(k3d.volume_slice(VOLUME, slice_z=5, **SLICE), mesh)
    plot.slice_viewer_mask_object_ids = [mesh.id]
    plot.camera_mode = mode
    bridge.show(plot)
    assert is_cut(bridge, mesh)
    assert bridge.json(mesh, "slice_planes") == []

    mesh.opacity = 0.5
    bridge.pump()
    plot.camera_mode = "trackball"
    bridge.pump()

    assert [bridge.json(mesh, "opacity"), bridge.json(mesh, "slice_planes")] == [0.5, []]


@VIEWERS
def test_a_series_of_slices_plays_in_the_slice_viewer(bridge, mode):
    series = k3d.volume_slice(VOLUME, slice_x=-1, slice_y=-1, slice_z={"0": 2, "1": 8}, **SLICE)
    fixed = k3d.volume_slice(VOLUME, slice_x=-1, slice_y=-1, slice_z=8, **SLICE)
    plot = bridge.plot(series, camera_mode=mode)
    other = bridge.plot(fixed, camera_mode=mode)
    bridge.show(plot, "a")
    bridge.show(other, "b")
    keys = bridge.json(series, "slice_z", "a")

    plot.time = 1.0
    bridge.pump()

    assert bridge.json(series, "slice_z", "a") == keys
    assert series.slice_z == {"0": 2, "1": 8}
    # the lower half of the volume sides has a camera of its own, framed on the first slice
    np.testing.assert_array_equal(bridge.image("a")[:180], bridge.image("b")[:180])
    assert bridge.errors() == []


@VIEWERS
def test_levels_of_a_reversed_range_stay_reversed(bridge, mode):
    cut = k3d.volume_slice(VOLUME, slice_z=5, color_map=SLICE["color_map"], color_range=[1, 0])
    bridge.show(bridge.plot(cut, camera_mode=mode))

    bridge.pointer("mouseMoved", 100, 60)
    drag(bridge, (100, 60), (130, 60))

    high, low = cut.color_range
    assert 0 < low < high < 1


def test_the_slice_viewer_takes_the_next_slice_when_its_own_is_removed(bridge):
    first, second, third = (k3d.volume_slice(VOLUME, slice_z=z, **SLICE) for z in (2, 5, 8))
    plot = bridge.plot(first, second)
    bridge.show(plot)
    assert plot.slice_viewer_object_id == first.id

    plot -= first
    bridge.pump()
    assert plot.slice_viewer_object_id == second.id

    plot -= second
    bridge.pump()
    plot += third
    bridge.pump()
    assert plot.slice_viewer_object_id == third.id


def test_camera_speeds_reach_the_volume_sides(bridge):
    cut = k3d.volume_slice(VOLUME, slice_x=5, slice_y=5, slice_z=5, **SLICE)
    given = {"camera_rotate_speed": 5.0, "camera_zoom_speed": 2.0, "camera_pan_speed": 0.7}
    live = bridge.plot(cut, camera_mode="volume_sides")
    fresh = bridge.plot(cut, camera_mode="volume_sides", **given)
    turned = []

    for plot in (fresh, live):
        bridge.show(plot)
        for name, value in given.items():
            setattr(plot, name, value)
        bridge.image()
        bridge.pointer("mouseMoved", 330, 260)
        drag(bridge, (330, 260), (370, 270))
        turned.append(bridge.image())
        bridge.hide("view")

    np.testing.assert_array_equal(turned[1], turned[0])


@VIEWERS
def test_a_mask_is_whole_in_another_plot_and_in_a_snapshot(bridge, mode):
    mesh = triangle(color=0xFF0000)
    cut = k3d.volume_slice(VOLUME, slice_x=5, slice_y=5, slice_z=5, **SLICE)
    plot = bridge.plot(cut, mesh, slice_viewer_object_id=cut.id)
    other = bridge.plot(mesh)
    plot.slice_viewer_mask_object_ids = [mesh.id]
    plot.camera_mode = mode
    bridge.show(plot)
    bridge.show(other, "other")

    # one edit in place and one that rebuilds
    mesh.color = 0x00FF00
    mesh.wireframe = False
    mesh.indices = np.array([[0, 2, 1]], np.uint32)
    fresh = bridge.plot(triangle(color=0x00FF00))
    bridge.show(fresh, "fresh")
    expected = bridge.image("fresh")

    assert np.abs(bridge.image("other") - expected).max() < 10
    assert is_cut(bridge, mesh)

    saved = bridge.js("let s = ''; plot('view').getSnapshot(1).forEach((b) => { s += String.fromCharCode(b); });"
                      "return plot('fresh').setSnapshot(btoa(s))"
                      ".then(() => Object.values(plot('fresh').getWorld().ObjectsListJson)"
                      ".filter((o) => o.type === 'Mesh').map((o) => [o.opacity, o.slice_planes.length]))")
    assert saved == [[1, 0]]
