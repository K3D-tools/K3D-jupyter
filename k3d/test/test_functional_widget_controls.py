"""The panel, the pointer and the plot's own settings: what they show and what they change, in the
view they are used in and in the others.
"""
import time

import numpy as np

import k3d

from .widget_bridge import CAMERA

VOLUME = np.random.default_rng(0).random((10, 11, 12), np.float32)
SLICE = {"color_map": k3d.matplotlib_color_maps.Viridis, "color_range": [0, 1]}
CONTROL = "plot(arguments[0]).GUI.controls.controllers.find((c) => c.property === arguments[1])"


def triangle(**kwargs):
    return k3d.mesh(np.array([[-1, 0, -1], [1, 0, -1], [0, 0, 1]], np.float32), [[0, 1, 2]],
                    side="double", **kwargs)


def blocks():
    return k3d.voxels(np.ones((4, 4, 4), np.uint8), color_map=[0xFF0000], outlines=False,
                      bounds=[-1, 1, -1, 1, -1, 1], compression_level=0)


def controls(bridge, obj, name="view"):
    return bridge.js("return Object.keys(plot(arguments[0]).gui_map[arguments[1]].controllersMap)",
                     name, obj.id)


def tick(bridge, control, value, name="view"):
    bridge.js(CONTROL + ".setValue(arguments[2])", name, control, value)
    bridge.pump()


def position(bridge, name="view"):
    return bridge.js("return plot(arguments[0]).getWorld().controls.getCameraArray()", name)


def test_minimum_fps_out_of_reach_keeps_a_picture_and_gives_it_back(bridge):
    ratio = "return plot('view').getWorld().renderer.getPixelRatio()"
    plot = bridge.plot(triangle())
    bridge.show(plot)
    full = bridge.js(ratio)

    plot.minimum_fps = 2000
    bridge.pump()
    time.sleep(6)
    assert full * 0.25 <= bridge.js(ratio) < full

    plot.minimum_fps = -1
    bridge.pump(until=lambda: bridge.js(ratio) == full, timeout=10)


def test_a_plot_detached_and_attached_again_works(bridge):
    clicked = []
    mesh = triangle()
    mesh.click_callback = clicked.append
    plot = bridge.plot(mesh, mode="callback")
    bridge.show(plot)
    before = bridge.image()
    listeners = "return ['resized', 'mouseClick', 'objectLoaded', 'objectRemoved'].map(function (e) {" \
                "return Object.keys(plot('view').getListeners().listeners[e]).length; })"
    count = bridge.js(listeners)
    driver = bridge.browser

    bridge.js(CONTROL + ".object.detachWidget()", "view", "detachWidget")
    bridge.pump(until=lambda: bridge.js("return Boolean(document.querySelector('.detachedInfo'))"))
    bridge.pump()
    assert len(driver.window_handles) == 2

    bridge.js("document.querySelector('.detachedInfo').click()")
    bridge.pump(until=lambda: bridge.js("var p = plot('view'); return Boolean(p && p.getObjectById(arguments[0]))",
                                        mesh.id))
    assert len(driver.window_handles) == 1
    np.testing.assert_array_equal(bridge.image(), before)

    bridge.click(240, 180)
    assert len(clicked) == 1

    plot.mode = "manipulate"
    bridge.pump()
    assert bridge.js("return Boolean(plot('view').getObjectById(arguments[0]).transformControls)", mesh.id)
    assert bridge.js(listeners) == count
    assert bridge.errors() == []


def test_a_view_closed_while_detached_closes_its_window(bridge):
    bridge.show(bridge.plot(triangle()))
    bridge.js("window.closing = plot('view')")
    bridge.js(CONTROL + ".object.detachWidget()", "view", "detachWidget")
    bridge.pump(until=lambda: bridge.js("return Boolean(document.querySelector('.detachedInfo'))"))
    bridge.pump()

    bridge.js("var world = window.closing.getWorld(), update = world.controls.update; window.loops = 0;"
              "world.controls.update = function () { window.loops++; update.apply(this, arguments); };")
    bridge.hide("view")
    time.sleep(0.5)

    assert len(bridge.browser.window_handles) == 1
    bridge.js("window.loops = 0")
    time.sleep(0.5)
    assert bridge.js("return window.loops") == 0


def test_voxels_painted_in_one_view_are_painted_in_the_others(bridge):
    voxels = blocks()
    plot = bridge.plot(voxels, mode="change", voxel_paint_color=0)
    bridge.show(plot, "a")
    bridge.show(plot, "b")
    before = bridge.image("b")

    bridge.click(240, 180, "a")
    # beside the voxels, where nothing is highlighted
    bridge.pointer("mouseMoved", 5, 5, "a")
    bridge.pump()

    painted = bridge.image("b")
    assert (painted != before).any()
    np.testing.assert_array_equal(bridge.image("a"), painted)


def test_the_highlight_leaves_the_voxels_with_the_pointer(bridge):
    hovered = []
    voxels = blocks()
    voxels.hover_callback = lambda *coord: hovered.append(coord)
    bridge.show(bridge.plot(voxels, mode="callback"))
    before = bridge.image()

    for outside in ((5, 5), (240, 500)):
        bridge.pointer("mouseMoved", 240, 180)
        bridge.pump()
        assert (bridge.image() != before).any()

        bridge.pointer("mouseMoved", *outside)
        bridge.pump()
        np.testing.assert_array_equal(bridge.image(), before)

    # the same voxel again is hovered again
    assert len(hovered) == 2 and hovered[0] == hovered[1]


def test_colour_controls_where_nothing_else_colours(bridge):
    points = np.eye(3, dtype=np.float32)
    plain = {
        k3d.points(points, point_size=0.1): ["color"],
        k3d.line(points): ["color"],
        k3d.vectors(points, points): ["origin_color", "head_color"],
        k3d.vector_field(np.ones((2, 2, 2, 3), np.float32)): ["origin_color", "head_color"],
    }
    coloured = {
        k3d.points(points, point_size=0.1, colors=[1, 2, 3]): "color",
        k3d.line(points, attribute=[0, 0.5, 1], **SLICE): "color",
        k3d.vectors(points, points, colors=[1, 2, 3, 4, 5, 6]): "head_color",
    }
    bridge.show(bridge.plot(*plain, *coloured))

    for obj, expected in plain.items():
        assert set(expected) <= set(controls(bridge, obj)), obj.type
    for obj, absent in coloured.items():
        assert absent not in controls(bridge, obj), obj.type


def test_the_menu_shown_again_has_the_planes_and_hides_the_gizmo_modes(bridge):
    planes = "return Object.keys(plot('view').GUI.clippingPlanes.clippingPlanes.map).length - 1"
    hidden = "return " + CONTROL + ".domElement.hidden"
    plot = bridge.plot(triangle(), clipping_planes=[[1, 0, 0, 0.5], [0, 1, 0, 1]])
    bridge.show(plot)
    before = [bridge.js(planes), bridge.js(hidden, "view", "manipulateMode")]

    plot.menu_visibility = False
    bridge.pump()
    plot.menu_visibility = True
    bridge.pump()

    assert before == [2, True]
    assert [bridge.js(planes), bridge.js(hidden, "view", "manipulateMode")] == before


def test_the_legend_of_a_plot_born_hidden_is_laid_out_when_shown(bridge):
    labels = "return Array.from(views[arguments[0]].el.querySelectorAll('svg.colorMapLegend g'))" \
             ".map(function (g) { return g.getAttribute('transform'); })"
    plot = bridge.plot(triangle(attribute=[0, 0.5, 1], **SLICE))
    bridge.show(plot, "shown")
    bridge.js("""
    var append = document.body.appendChild;

    document.body.appendChild = function (el) { el.style.display = 'none'; return append.call(document.body, el); };
    show(arguments[0], 'view');
    document.body.appendChild = append;
    """, plot.comm.comm_id)
    bridge.pump(until=lambda: bridge.js("return Boolean(plot('view'))"))
    bridge.pump()
    bridge.js("views.view.el.style.display = 'block'")
    bridge.pump(quiet=1.0)

    assert bridge.js(labels, "shown")
    assert bridge.js(labels, "view") == bridge.js(labels, "shown")


def test_an_object_rebuilt_under_its_gizmo_frees_the_camera(bridge):
    enabled = "return plot('view').getWorld().controls.enabled"
    mesh, other = triangle(), triangle()
    bridge.show(bridge.plot(mesh, other, mode="manipulate"))

    bridge.js("plot('view').getObjectById(arguments[0]).transformControls.dragging = true", mesh.id)
    assert bridge.js(enabled) is False

    mesh.wireframe = True
    bridge.pump()

    assert bridge.js(enabled) is True
    assert bridge.js("return arguments[0].map(function (id) {"
                     "return plot('view').getObjectById(id).transformControls.enabled; })",
                     [mesh.id, other.id]) == [True, True]


def test_auto_fit_ticked_in_the_panel_fits_the_view_it_is_ticked_in(bridge):
    plot = bridge.plot(triangle())
    bridge.show(plot, "a")
    bridge.show(plot, "b")

    tick(bridge, "cameraAutoFit", True, "a")

    assert plot.camera_auto_fit is True
    assert not np.allclose(position(bridge, "a"), CAMERA)
    np.testing.assert_allclose(position(bridge, "a"), position(bridge, "b"), atol=1e-4)


def test_the_grid_fits_as_soon_as_it_is_told_to(bridge):
    cloud = k3d.points([[0, 0, 0], [3, 3, 3]], point_size=0.2)
    plot = bridge.plot(cloud, grid_auto_fit=False)
    fitted = bridge.plot(cloud)
    plot.grid_visible = fitted.grid_visible = True
    bridge.show(plot, "a")
    bridge.show(fitted, "b")

    plot.grid_auto_fit = True
    bridge.pump()

    np.testing.assert_array_equal(bridge.image("a"), bridge.image("b"))


def test_the_grid_goes_back_to_its_box_when_told_not_to_fit(bridge):
    cloud = k3d.points([[0, 0, 0], [3, 3, 3]], point_size=0.2)
    grid = [-2, -1, 0, 4, 3, 5]
    plot = bridge.plot(cloud, grid=grid)
    fixed = bridge.plot(cloud, grid=grid, grid_auto_fit=False)
    plot.grid_visible = fixed.grid_visible = True
    bridge.show(plot, "a")
    bridge.show(fixed, "b")

    plot.grid_auto_fit = False
    bridge.pump()

    np.testing.assert_array_equal(bridge.image("a"), bridge.image("b"))


def test_a_plane_follows_the_camera_only_while_the_menu_shows_it_does(bridge):
    follow = "plot('view').GUI.clippingPlanes.clippingPlanes.map[0].folder.controllers[4].getValue()()"
    plot = bridge.plot(triangle(), clipping_planes=[[1, 0, 0, 0.5]])
    bridge.show(plot)
    bridge.js(follow)
    bridge.pump()
    followed = list(plot.clipping_planes[0])

    plot.menu_visibility = False
    bridge.pump()
    plot.camera = [5, 1, 2, 0, 0, 0, 0, 0, 1]
    bridge.pump()

    assert followed != [1, 0, 0, 0.5]
    assert list(plot.clipping_planes[0]) == followed


def test_the_height_changes_a_plot_on_screen(bridge):
    plot = bridge.plot(triangle())
    bridge.show(plot)

    plot.height = 500
    bridge.pump()

    assert bridge.image().shape == (500, 480, 3)


def test_a_dozen_planes_keep_a_folder_each(bridge):
    planes = [[1, 0, 0, 2 + i] for i in range(12)]
    plot = bridge.plot(triangle(), clipping_planes=planes)
    bridge.show(plot)

    for shift in (0.1, 0.2, 0.3):
        plot.clipping_planes = [plane[:3] + [plane[3] + shift] for plane in planes]
        bridge.pump()

    assert bridge.js("return plot('view').GUI.clippingPlanes.folders.map(function (f) { return f._title; })") \
        == ["Plane #%d" % (i + 1) for i in range(12)]


def test_checkboxes_in_groups_follow_the_legend_and_the_slice_viewer(bridge):
    meshes = [triangle(attribute=[0, 0.5, 1], group="left", **SLICE) for _ in range(2)]
    cuts = [k3d.volume_slice(VOLUME, slice_z=5, group="right", **SLICE) for _ in range(2)]
    bridge.show(bridge.plot(*meshes, *cuts))
    checked = "var name = arguments[1]; return arguments[0].map(function (id) {" \
              "return plot('view').gui_map[id].controllersMap[name].$input.checked; })"

    for objects, control in ((meshes, "colorLegend"), (cuts, "sliceViewer")):
        for i in (1, 0):
            bridge.slide(objects[i], control, True)
            assert bridge.js(checked, [obj.id for obj in objects], control) == [i == 0, i == 1]


def test_slice_sliders_reach_the_end_of_a_new_volume(bridge):
    limits = "var c = plot('view').gui_map[arguments[0]].controllersMap; return ['x', 'y', 'z']" \
             ".map(function (axis) { return c['slice_' + axis]._max; })"
    cut = k3d.volume_slice(VOLUME, slice_z=5, **SLICE)
    bridge.show(bridge.plot(cut))
    assert bridge.js(limits, cut.id) == [11, 10, 9]

    cut.volume = np.zeros((30, 31, 32), np.float32)
    bridge.pump()

    assert bridge.js(limits, cut.id) == [31, 30, 29]


def test_fewer_planes_from_python_after_one_was_deleted_in_the_panel(bridge):
    folders = "return plot('view').GUI.clippingPlanes.folders.map(function (f) { return f._title; })"
    plot = bridge.plot(triangle(), clipping_planes=[[1, 0, 0, 0.5], [0, 1, 0, 1], [0, 0, 1, 1]])
    bridge.show(plot)
    bridge.js("var c = plot('view').GUI.clippingPlanes.clippingPlanes.map[1].folder.controllers;"
              "c[c.length - 1].object.delete();")
    bridge.pump()
    left = [list(plane) for plane in plot.clipping_planes]

    plot.clipping_planes = [[0, 0, 1, 0]]
    bridge.pump()

    assert left == [[1, 0, 0, 0.5], [0, 0, 1, 1]]
    assert bridge.js(folders) == ["Plane #1"]
    assert bridge.js("return plot('view').parameters.clippingPlanes") == [[0, 0, 1, 0]]
