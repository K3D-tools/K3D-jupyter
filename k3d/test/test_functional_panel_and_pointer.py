"""What the panel offers after a change, and what a drag does where it seldom starts."""
import numpy as np
import pytest

import k3d

from .live_edit import differing, ink
from .widget_bridge import CAMERA

VOLUME = np.random.default_rng(0).random((10, 12, 14), np.float32)
AXIS = np.linspace(-1, 1, 14, dtype=np.float32)
BALL = 1 - np.sqrt(sum(a * a for a in np.meshgrid(AXIS, AXIS, AXIS, indexing="ij")))
WINDOW = {"color_map": k3d.matplotlib_color_maps.Viridis, "color_range": [0, 1]}
POINTS = np.random.default_rng(1).random((6, 3), np.float32) - 0.5
QUAD = np.array([[-1, 0, -1], [1, 0, -1], [1, 0.3, 1], [-1, 0, 1]], np.float32)

# where the x arrow of the gizmo is on the screen
HANDLE = """
    const world = plot('view').getWorld();
    const { camera } = world;
    const obj = plot('view').getObjectById(arguments[0]);
    obj.updateMatrixWorld();
    const at = camera.position.clone().setFromMatrixPosition(obj.matrixWorld);
    at.x += at.distanceTo(camera.position) * 1.9 * Math.tan(Math.PI * camera.fov / 360) / 4 * 0.35;
    at.project(camera);
    return [(at.x + 1) / 2 * world.width, (1 - at.y) / 2 * world.height];
"""
CONTROLLERS = """
    const folder = plot(arguments[0]).gui_map[arguments[1]].controllersMap;
    return Object.keys(folder).filter((name) => folder[name]).sort();
"""
TIMELINE = """
    const { controllersMap } = plot('view').GUI.controls;
    return [controllersMap.time._min, controllersMap.time._max, controllersMap.autoPlay._name,
        plot('view').timeSeriesAnimationGUI.domElement.hidden];
"""


def quad(**kwargs):
    return k3d.mesh(QUAD, [[0, 1, 2], [0, 2, 3]], side="double", **kwargs)


def camera(bridge):
    return np.array(bridge.js("return plot('view').getWorld().controls.getCameraArray()"))


def turned(before, after):
    """Degrees between two views."""
    a, b = (c[:3] - c[3:6] for c in (before, after))

    return np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def sides(bridge, mode="volume_sides"):
    obj = k3d.volume_slice(VOLUME, slice_x=7, slice_y=6, slice_z=5, **WINDOW)

    return bridge.plot(obj, camera_mode=mode, slice_viewer_object_id=obj.id, menu_visibility=False)


def test_a_drag_in_the_3d_quarter_goes_by_its_present_size(bridge):
    bridge.show(sides(bridge))
    angles = []

    for width in (480, 900):
        bridge.js("views.view.el.style.width = arguments[0] + 'px'", width)
        bridge.pump(quiet=1)
        before = camera(bridge)
        bridge.drag((width * 0.7, 260), (width * 0.8, 260))
        angles.append(turned(before, camera(bridge)))

    assert angles[0] > 5
    assert angles[1] == pytest.approx(angles[0], rel=0.15)


@pytest.mark.parametrize("mode, start", [("slice_viewer", (240, 320)), ("volume_sides", (120, 170))])
def test_zooming_in_stops_at_the_slice(bridge, mode, start):
    side = """
        const { controls, camera } = plot('view').getWorld();
        if (controls.beforeRender) { controls.beforeRender(0); }
        const depth = camera.position.z - controls.target.z;
        if (controls.beforeRender) { controls.afterRender(0); }
        return depth;
    """
    bridge.show(sides(bridge, mode))
    depths = [bridge.js(side)]
    end = (start[0], start[1] - (300 if mode == "slice_viewer" else 165))

    for _ in range(6):
        bridge.drag(start, end, button="middle")
        depths.append(bridge.js(side))

    assert len(set(np.sign(depths))) == 1
    assert abs(depths[-1]) < abs(depths[0]) / 5

    bridge.drag(end, start, button="middle")
    assert abs(bridge.js(side)) > abs(depths[-1]) * 2


@pytest.mark.parametrize("live", [False, True])
def test_the_finest_shadow_the_panel_offers_is_drawn(bridge, live):
    volume = k3d.volume(BALL, shadow="dynamic", shadow_res=64 if live else 512, **WINDOW)
    bridge.show(bridge.plot(volume))

    if live:
        bridge.slide(volume, "shadow_res", 512)
        assert volume.shadow_res == 512

    assert ink(bridge.image()) > 1000
    volume.color_range = [5, 6]
    assert ink(bridge.image()) == 0


@pytest.mark.parametrize("factory", [k3d.volume, k3d.mip])
def test_a_volume_follows_its_gizmo(bridge, factory):
    volume = factory(BALL, **WINDOW)
    plot = bridge.plot(volume, mode="manipulate", menu_visibility=False)
    bridge.show(plot)
    x, y = bridge.js(HANDLE, volume.id)
    bare = "plot('view').getObjectById(arguments[0]).transformControls.getHelper().visible = false"

    bridge.js(bare, volume.id)
    start = bridge.image()
    bridge.drag((x, y), (x + 60, y + 12), release=False)
    held = bridge.image()
    bridge.pointer("mouseReleased", x + 60, y + 12)
    bridge.pump()
    plot.mode = "view"

    assert differing(start, held) > 1000
    assert differing(held, bridge.image()) < 50


def test_a_click_on_the_gizmo_leaves_a_moving_object_its_series(bridge):
    there = np.eye(4, dtype=np.float32)
    there[0, 3] = 1
    mesh = quad(model_matrix={0: np.eye(4, dtype=np.float32), 1: there})
    bridge.show(bridge.plot(mesh, mode="manipulate", menu_visibility=False))

    x, y = bridge.js(HANDLE, mesh.id)
    bridge.click(x, y)
    assert isinstance(mesh.model_matrix, dict)

    bridge.drag((x, y), (x + 40, y))
    assert not isinstance(mesh.model_matrix, dict)


def test_the_timeline_comes_back_with_the_menu(bridge):
    mesh = quad(opacity={0: 1.0, 10: 0.5})
    plot = bridge.plot(mesh)
    bridge.show(plot)
    seen = []

    for _ in range(2):
        seen.append(bridge.js(TIMELINE))
        plot.menu_visibility = False
        bridge.pump()
        plot.menu_visibility = True
        bridge.pump()

    assert seen[0] == [0, 10, "Play loop", False]
    assert seen[1] == seen[0]

    # played in the page alone: the clock would keep the bridge busy
    bridge.js("""
        const view = plot('view');
        view.leadsTime = () => false;
        view.startAutoPlay();
        view.setMenuVisibility(false);
        view.setMenuVisibility(true);
    """)
    assert bridge.js(TIMELINE)[2] == "Stop loop"
    bridge.js("plot('view').stopAutoPlay()")
    assert bridge.js(TIMELINE)[2] == "Play loop"


@pytest.mark.parametrize("make, trait, value", [
    (lambda **kw: k3d.points(POINTS, point_size=0.2, **kw), "shader", ("3d", "mesh")),
    (lambda **kw: k3d.points(POINTS, point_size=0.2, **kw), "colors", ([], np.arange(6, dtype=np.uint32))),
    (lambda **kw: k3d.vectors(POINTS, POINTS, **kw), "colors", ([], np.arange(12, dtype=np.uint32))),
    (quad, "transmission", (0.0, 0.4)),
    (quad, "opacity", (0.5, {0: 1.0, 1: 0.5})),
    (lambda **kw: k3d.volume(BALL, color_map=WINDOW["color_map"], **kw), "color_range",
     ([0, 1], {0: [0, 1], 1: [0, 0.5]})),
], ids=["shader", "points-colors", "vectors-colors", "transmission", "series", "range-series"])
def test_the_panel_offers_after_an_edit_what_it_offers_from_the_start(bridge, make, trait, value):
    for before, after in (value, value[::-1]):
        if trait == "transmission" and after == 0.0:
            continue  # the slider that was moved to zero stays to be moved back

        live, fresh = make(**{trait: before}), make(**{trait: after})
        bridge.show(bridge.plot(live), "live")
        bridge.show(bridge.plot(fresh), "fresh")
        setattr(live, trait, after)
        bridge.pump()

        assert bridge.js(CONTROLLERS, "live", live.id) == bridge.js(CONTROLLERS, "fresh", fresh.id)
        bridge.hide("live", "fresh")


def test_a_key_let_go_in_another_window_does_not_stay_down(bridge):
    bridge.show(bridge.plot(quad(), camera_mode="trackball", menu_visibility=False))
    bridge.js("document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Alt', altKey: true }));"
              "window.dispatchEvent(new Event('blur'));")
    before = camera(bridge)
    bridge.drag((240, 180), (240, 240))
    after = camera(bridge)

    np.testing.assert_allclose(before, CAMERA, atol=1e-3)
    assert turned(before, after) > 5


@pytest.mark.parametrize("make, trait", [
    (lambda: k3d.line([[0, 0, 0], [1, 1, 1]], width=0.02), "width"),
    (lambda: k3d.points(POINTS, point_size=0.2), "point_size"),
    (lambda: k3d.text("k3d", size=0.5), "size"),
    (lambda: k3d.vectors(POINTS, POINTS, head_size=0.3, line_width=0.02), "line_width"),
    (lambda: k3d.volume(BALL, gradient_step=0.005, **WINDOW), "gradient_step"),
    (lambda: k3d.label("k3d", max_length=0.8), "max_length"),
], ids=["width", "point_size", "size", "line_width", "gradient_step", "max_length"])
def test_the_wheel_over_a_field_of_a_size_stays_in_what_python_takes(bridge, make, trait):
    obj = make()
    bridge.show(bridge.plot(obj))
    before = getattr(obj, trait)

    for turn, lower in ((100, True), (-100, False)):
        for _ in range(3):
            bridge.js("""
                const { $input } = plot('view').gui_map[arguments[0]].controllersMap[arguments[1]];
                $input.focus();
                $input.dispatchEvent(new Event('focus'));
                $input.dispatchEvent(new WheelEvent('wheel', { deltaY: arguments[2], cancelable: true }));
            """, obj.id, trait, turn)
            bridge.pump()

        value = getattr(obj, trait)
        page = bridge.js("return plot('view').getWorld().ObjectsListJson[arguments[0]][arguments[1]]", obj.id, trait)
        assert page == pytest.approx(value, abs=1e-5)

        if trait == "max_length":
            assert 0 <= value <= 1  # a slider, from end to end in a notch
        else:
            assert before / 3 < value < before if lower else value > before / 3


@pytest.mark.parametrize("mode", ["trackball", "orbit"])
def test_the_mouse_turns_the_camera_right_after_a_touch(bridge, mode):
    bridge.show(bridge.plot(quad(), camera_mode=mode, menu_visibility=False))
    x, y = bridge.js("const box = plot('view').getWorld().targetDOMNode.getBoundingClientRect();"
                     "return [box.x + 240, box.y + 180]")

    for kind, points in (("touchStart", [{"x": x, "y": y}]), ("touchEnd", [])):
        bridge.browser.execute_cdp_cmd("Input.dispatchTouchEvent", {"type": kind, "touchPoints": points})

    bridge.pump()
    before = camera(bridge)
    bridge.drag((240, 180), (300, 180))

    assert turned(before, camera(bridge)) > 5


@pytest.mark.parametrize("mode", ["volume_sides", "slice_viewer"])
def test_the_slices_are_found_without_the_menu(bridge, mode):
    obj = k3d.volume_slice(VOLUME, slice_x=7, slice_y=6, slice_z=5, **WINDOW)
    plot = bridge.plot(obj, camera_mode=mode, menu_visibility=False)
    bridge.show(plot)

    assert plot.slice_viewer_object_id == obj.id
    assert bridge.js("return plot('view').parameters.sliceViewerObjectId") == obj.id


def test_a_click_lands_where_the_pointer_is_under_css_zoom(bridge):
    bridge.show(bridge.plot(quad(), menu_visibility=False))
    bridge.js("views.view.el.style.zoom = '1.5';"
              "plot('view').on(plot('view').events.MOUSE_CLICK, function (at) { window.clickedAt = at; });")
    bridge.pump(quiet=1)
    left, top, width, height = bridge.js(
        "var c = plot('view').getWorld().renderer.domElement.getBoundingClientRect();"
        "var v = views.view.el.getBoundingClientRect();"
        "return [c.left - v.left, c.top - v.top, c.width, c.height];")

    bridge.click(left + 0.3 * width, top + 0.4 * height)
    at = bridge.js("return window.clickedAt")

    assert [at["x"], at["y"]] == pytest.approx([-0.4, 0.2], abs=0.02)
