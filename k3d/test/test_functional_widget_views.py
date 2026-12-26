"""A change made in the page - panel, gizmo, pointer - reaches the kernel, the page's own
description of the object and every other view of the plot, once each.
"""
import base64
import json
import time
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import k3d

QUAD = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], np.float32)
FACES = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)


def triangle(**kwargs):
    return k3d.mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], np.float32), [[0, 1, 2]],
                    side="double", **kwargs)


def png(size):
    pixels = np.random.default_rng(0).integers(0, 255, (size, size, 3), np.uint8)
    out = BytesIO()
    Image.fromarray(pixels).save(out, "PNG")

    return out.getvalue()


def updates(bridge, widget, key):
    """Values of one trait the page sent, in order."""
    return [data["state"][key] for comm_id, data in bridge.sent
            if comm_id == widget.comm.comm_id and data["method"] == "update" and key in data["state"]]


def test_every_edit_of_an_array_in_the_panel_arrives(bridge):
    mesh = triangle(attribute=[0, 0.5, 1], color_range=[0, 1],
                    color_map=k3d.matplotlib_color_maps.Viridis)
    bridge.show(bridge.plot(mesh))

    for low in (-1.0, -2.0, -3.0):
        bridge.slide(mesh, "_color_range_low", low)

        assert mesh.color_range == [low, 1.0]
        assert bridge.json(mesh, "color_range") == [low, 1.0]

    assert len(updates(bridge, mesh, "color_range")) == 3


def test_every_edit_of_a_plane_in_the_panel_arrives(bridge):
    sliced = triangle(slice_planes=[[1, 0, 0, -0.5]])
    plot = bridge.plot(sliced)
    bridge.show(plot)

    bridge.js("plot('view').GUI.clippingPlanes.clippingPlanes.map.addNew.object.addPlane()")
    bridge.pump()
    assert plot.clipping_planes == [[1, 0, 0, 0]]

    for constant in (-0.4, -0.3):
        bridge.js("plot('view').GUI.clippingPlanes.clippingPlanes.map[0].folder.controllers[3]"
                  ".setValue(arguments[0])", constant)
        bridge.js("plot('view').gui_map[arguments[0]].controllersMap.slice_planes.slicePlanes.map[0].folder.controllers[3]"
                  ".setValue(arguments[1])", sliced.id, constant)
        bridge.pump()

        assert plot.clipping_planes == [[1, 0, 0, constant]]
        assert sliced.slice_planes == [[1, 0, 0, constant]]
        assert bridge.json(sliced, "slice_planes") == [[1, 0, 0, constant]]


def test_the_panel_of_a_mesh_sliced_by_a_series_of_planes(bridge):
    count = "var f = plot('view').gui_map[arguments[0]].controllersMap.slice_planes;" \
            "return f ? Object.keys(f.slicePlanes.map).length - 1 : -1"
    sliced = triangle(slice_planes={0: [[1, 0, 0, -0.5]], 1: [[1, 0, 0, -0.2]]})
    bridge.show(bridge.plot(sliced))

    # a time series has no widgets
    assert bridge.js(count, sliced.id) == -1

    sliced.slice_planes = [[1, 0, 0, -0.5], [0, 0, 1, -0.5]]
    bridge.pump()
    assert bridge.js(count, sliced.id) == 2

    sliced.slice_planes = {0: [[1, 0, 0, -0.5]], 1: [[1, 0, 0, -0.2]]}
    bridge.pump()
    assert bridge.js(count, sliced.id) == -1
    assert bridge.errors() == []


def test_the_panel_of_one_view_changes_the_others(bridge):
    mesh = triangle(color=0xFF0000)
    plot = bridge.plot(mesh)
    bridge.show(plot, "a")
    bridge.show(plot, "b")

    bridge.slide(mesh, "color", 0x00FF00, name="a")

    assert mesh.color == 0x00FF00
    np.testing.assert_array_equal(bridge.image("a"), bridge.image("b"))
    # one message up, and nothing the second view did came back as another
    assert updates(bridge, mesh, "color") == [0x00FF00]

    bridge.js("plot('a').dispatch(plot('a').events.PARAMETERS_CHANGE,"
              " { key: 'grid_visible', value: true })")
    bridge.pump()

    assert plot.grid_visible is True
    assert bridge.js("return plot('b').parameters.gridVisible") is True


def test_a_camera_moved_in_one_view_settles_in_both(bridge):
    plot = bridge.plot(triangle())
    bridge.show(plot, "a")
    bridge.show(plot, "b")
    bridge.sent.clear()

    bridge.js("var c = plot('a').getWorld().controls; c.object.position.set(3, -2, 1); c.update();"
              "c.dispatchEvent({ type: 'change' });")
    bridge.pump(quiet=1.0)

    np.testing.assert_allclose(plot.camera[:3], [3, -2, 1], atol=1e-4)
    assert len(updates(bridge, plot, "camera")) <= 2

    position = "var p = plot(arguments[0]).getWorld().camera.position; return [p.x, p.y, p.z]"
    np.testing.assert_allclose(bridge.js(position, "b"), [3, -2, 1], atol=1e-4)


def test_an_object_moved_by_the_gizmo_stays_moved(bridge):
    mesh = triangle()
    plot = bridge.plot(mesh, mode="manipulate")
    bridge.show(plot, "a")
    bridge.show(plot, "b")

    bridge.js("""
    var object = plot('a').getObjectById(arguments[0]), gizmo = object.transformControls;

    gizmo.dispatchEvent({ type: 'dragging-changed', value: true });
    object.position.x = -1;
    object.updateMatrix();
    gizmo.dispatchEvent({ type: 'dragging-changed', value: false });
    """, mesh.id)
    bridge.pump()
    plot.mode = "view"

    assert mesh.model_matrix[0][3] == -1
    assert bridge.json(mesh, "model_matrix", "a")[3] == -1

    moved = bridge.image("a")
    np.testing.assert_array_equal(bridge.image("b"), moved)

    # a change that rebuilds the object rebuilds it where it stands
    mesh.wireframe = True
    mesh.wireframe = False
    np.testing.assert_array_equal(bridge.image("a"), moved)


def test_voxels_painted_in_the_page_can_be_fetched_again_and_again(bridge):
    voxels = k3d.voxels(np.ones((4, 4, 4), np.uint8), color_map=[0xFF0000], outlines=False,
                        bounds=[-1, 1, -1, 1, -1, 1], compression_level=0)
    bridge.show(bridge.plot(voxels, mode="change", voxel_paint_color=0))

    for erased in (1, 2, 3):
        bridge.click(240, 180)
        voxels.fetch_data("voxels")
        bridge.pump()

        assert np.count_nonzero(voxels.voxels) == 64 - erased


def test_no_answer_is_too_long_for_the_server(bridge):
    noise = np.random.RandomState(0).randint(0, 2, (180, 180, 180), np.uint8)
    voxels = k3d.voxels(noise, color_map=[0xFF0000], outlines=False, compression_level=0, visible=False)
    plot = bridge.plot(voxels)
    bridge.show(plot)
    bridge.pump()
    bridge.js("__k3dWidgets.objects[arguments[0]].attributes.voxels.data[0] = 7", voxels.id)
    bridge.sent.clear()
    plot.fetch_snapshot(0)
    voxels.fetch_data("voxels")
    bridge.pump(until=lambda: plot.snapshot and voxels.voxels[0, 0, 0] == 7)

    # tornado's limit is 10 MB
    assert max(len(json.dumps(data, default=str)) for _, data in bridge.sent) < 5e6
    assert max(sum(sizes) for sizes in bridge.sent_buffers) < 5e6
    assert len(plot.snapshot) > 6e6 and plot.snapshot.rstrip().endswith("</html>")
    np.testing.assert_array_equal(voxels.voxels.ravel()[1:], noise.ravel()[1:])


def test_plots_side_by_side_narrow_with_the_page(bridge):
    bridge.show(bridge.plot(triangle()), "a")
    bridge.show(bridge.plot(triangle()), "b")
    widths = bridge.browser.execute_async_script("""
        const done = arguments[0];
        const row = document.createElement('div');

        row.style = 'display: flex; width: 900px';
        document.body.appendChild(row);
        row.append(...document.querySelectorAll('.k3d-plot'));

        const plots = [...row.children];
        const measure = () => plots.map((e) => Math.round(e.getBoundingClientRect().width));

        setTimeout(() => {
            const wide = measure();
            row.style.width = '500px';
            setTimeout(() => done([wide, measure()]), 500);
        }, 500);
    """)

    assert widths == [[450, 450], [250, 250]]


def test_the_same_answer_twice_still_arrives(bridge):
    mesh = triangle()
    plot = bridge.plot(mesh)
    bridge.show(plot)
    frames = []

    @plot.yield_screenshots
    def film():
        for color in (0xFF0000, 0x0000FF, 0x0000FF, 0x0000FF, 0x00FF00):
            mesh.color = color
            plot.fetch_screenshot(True)
            frames.append((yield))

        frames.append(None)

    film()
    bridge.pump(until=lambda: len(frames) == 6)

    assert frames[1] == frames[2] == frames[3] != frames[4]


def test_an_object_added_back_while_another_loads_stays(bridge):
    mesh = triangle()
    plot = bridge.plot(mesh)
    bridge.show(plot)

    texture = k3d.texture(png(1500), file_format="png")
    plot += texture
    texture_added = bridge.take()
    plot -= mesh
    plot += mesh

    bridge.js("""
    var k3d = plot('view'), load = k3d.load, readded = arguments[1], id = arguments[2];

    k3d.load = function (json) {
        var loading = load.call(k3d, json);

        if (json.objects[0].id === id) { readded.forEach(function (m) { push([m]); }); }

        return loading;
    };
    push(arguments[0]);
    """, texture_added, bridge.take(), texture.id)
    in_scene = "return Boolean(plot('view').getObjectById(arguments[0]))"
    bridge.pump(until=lambda: bridge.js(in_scene, texture.id))
    bridge.pump()

    assert bridge.js(in_scene, mesh.id)


STL_TEXT = b"""solid a
facet normal 0 0 1
outer loop
vertex 0 0 0
vertex 1 0 0
vertex 0 0 1
endloop
endfacet
endsolid a
"""
STL_BINARY = (bytes(80) + np.uint32(1).tobytes()
              + np.array([0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1], np.float32).tobytes() + bytes(2))


@pytest.mark.parametrize("content", [STL_TEXT, STL_BINARY], ids=["text", "binary"])
def test_an_stl_file_dropped_on_the_plot_is_shown(bridge, content):
    mesh = triangle()
    plot = bridge.plot(mesh)
    bridge.show(plot)

    bridge.js("""
    var event = new DragEvent('drop', { bubbles: true, cancelable: true });
    var data = new DataTransfer();

    data.items.add(new File([new Uint8Array(arguments[0])], 'part.stl'));
    Object.defineProperty(event, 'dataTransfer', { value: data });
    plot('view').getWorld().targetDOMNode.dispatchEvent(event);
    """, list(content))
    registry = "return Object.keys(plot('view').getWorld().ObjectsById).length"
    bridge.pump(until=lambda: bridge.js(registry) == 2)

    # and it does not get in the way of the plot's own objects
    plot -= mesh
    bridge.pump()
    plot += mesh
    bridge.pump()

    assert bridge.js(registry) == 2
    assert bridge.errors() == []


def test_a_click_goes_through_what_the_clipping_planes_cut_away(bridge):
    clicked = []
    front = k3d.mesh(QUAD * 0.9, FACES, side="double")
    back = k3d.mesh(QUAD + np.float32([0, 1, 0]), FACES, side="double")
    points = k3d.points([[0.5, -0.75, 0.3]], point_size=0.5, shader="3d")

    for name, obj in (("front", front), ("back", back), ("points", points)):
        obj.click_callback = lambda param, name=name: clicked.append(name)

    plot = bridge.plot(front, back, points, mode="callback")
    bridge.show(plot)
    bridge.click(240, 180)
    plot.clipping_planes = [[0, 1, 0, 0.2]]
    bridge.pump()
    bridge.click(240, 180)
    plot.clipping_planes = [[0, 1, 0, -0.5]]
    bridge.pump()
    bridge.click(240, 180)

    assert clicked == ["points", "front", "back"]


def test_the_section_of_a_sliced_mesh_answers_a_click(bridge):
    clicked = []
    mesh = k3d.mesh(QUAD, FACES, side="double", slice_planes=[[1, 0, 0, 0]])
    mesh.click_callback = clicked.append
    bridge.show(bridge.plot(mesh, mode="callback"))

    bridge.click(240, 170)
    assert len(clicked) == 1

    # on the cut, in the triangle it says
    x, y, z = clicked[0]["position"]
    assert abs(x) < 1e-5 and abs(y) < 1e-5 and z > 0
    assert clicked[0]["face"] == FACES[clicked[0]["face_index"]].tolist()

    # beside the line there is the mesh, but nothing drawn
    bridge.click(200, 170)
    assert len(clicked) == 1
    assert bridge.errors() == []


def test_hovering_voxels_reports_each_one_once_and_lets_the_plot_rest(bridge):
    hovered = []
    voxels = k3d.voxels(np.ones((4, 4, 4), np.uint8), color_map=[0xFF0000], bounds=[-1, 1, -1, 1, -1, 1])
    voxels.hover_callback = lambda x, y, z: hovered.append((x, y, z))
    bridge.show(bridge.plot(voxels, mode="callback"))

    for x in range(200, 290, 5):
        bridge.pointer("mouseMoved", x, 180)
        bridge.pump(quiet=0.1)

    assert len(hovered) > 1
    assert all(a != b for a, b in zip(hovered, hovered[1:], strict=False))

    bridge.js("window.frames_drawn = 0;"
              "plot('view').on(plot('view').events.RENDERED, function () { window.frames_drawn++; });")
    bridge.pump(quiet=1.0)

    assert bridge.js("return window.frames_drawn") == 0


def test_a_slice_through_a_volume_series_has_its_panel(bridge):
    volume = np.random.default_rng(0).random((4, 6, 8), np.float32)
    cut = k3d.volume_slice({"0": volume, "1": volume}, slice_x=2)
    bridge.show(bridge.plot(cut))

    limits = "var c = plot('view').gui_map[arguments[0]].controllersMap; return ['x', 'y', 'z']" \
             ".map(function (axis) { return c['slice_' + axis]._max; })"

    assert bridge.js("return Boolean(plot('view').getObjectById(arguments[0]))", cut.id)
    assert bridge.js(limits, cut.id) == [7, 5, 3]
    assert bridge.errors() == []


def _play(bridge, seconds, name="view"):
    """Seconds of the plot against seconds of the clock while it plays."""
    now = "var p = plot(arguments[0]); return [p.parameters.time, performance.now() / 1000];"
    start = bridge.js(now, name)
    deadline = time.time() + seconds

    while time.time() < deadline:
        bridge._exchange()
        time.sleep(0.02)

    end = bridge.js(now, name)

    return (end[0] - start[0]) / (end[1] - start[1])


def test_two_views_play_at_the_speed_of_one(bridge):
    mesh = triangle()
    mesh.vertices = {t: mesh.vertices * (1 + t / 100) for t in (0, 50)}
    plot = bridge.plot(mesh, fps=10)
    bridge.show(plot, "a")
    bridge.show(plot, "b")
    plot.start_auto_play()

    assert _play(bridge, 3, "a") == pytest.approx(1.0, abs=0.2)

    # the other one takes over from the view that led
    bridge.js("hide('a')")
    assert _play(bridge, 2, "b") == pytest.approx(1.0, abs=0.3)

    plot.stop_auto_play()
    bridge.pump()
    assert not bridge.js("return plot('b').autoPlayed")


def test_a_plot_started_before_it_is_shown_plays(bridge):
    mesh = triangle()
    mesh.vertices = {t: mesh.vertices * (1 + t / 100) for t in (0, 50)}
    plot = bridge.plot(mesh, fps=10)
    plot.start_auto_play()
    bridge._exchange()
    bridge.js("show(arguments[0], 'view')", plot.comm.comm_id)
    bridge.pump(until=lambda: bridge.js("return Boolean(plot('view') && plot('view').autoPlayed)"))
    assert _play(bridge, 1) > 0.5

    # stopped in the panel, the next view stays still
    bridge.js("plot('view').stopAutoPlay()")
    bridge.pump()
    assert plot._auto_play is False


def test_custom_data_set_live_reaches_the_page(bridge):
    plot = bridge.plot(triangle(), custom_data={"a": 1})
    bridge.show(plot)
    plot.custom_data = {"a": np.arange(2)}
    bridge.pump()

    assert bridge.js("return plot('view').parameters.customData") == {"a": [0, 1]}


def _picture(plot):
    return np.asarray(Image.open(BytesIO(base64.b64decode(plot.screenshot))).convert("RGB")).astype(int)


def test_yielded_screenshots_come_one_for_one_with_two_views(bridge):
    mesh = triangle()
    plot = bridge.plot(mesh)
    bridge.show(plot, "a")
    bridge.show(plot, "b")
    seen = []

    @plot.yield_screenshots
    def film():
        for color in (0xFF0000, 0x00FF00, 0x0000FF):
            mesh.color = color
            plot.fetch_screenshot(only_canvas=True)
            seen.append((yield))

    film()
    bridge.pump(until=lambda: len(seen) == 3)

    for i, data in enumerate(seen):
        image = np.asarray(Image.open(BytesIO(data)).convert("RGB")).astype(int)
        drawn = image[image.min(axis=2) < 100]
        assert drawn.mean(axis=0).argmax() == i


def test_a_screenshot_has_what_was_added_before_it(bridge):
    plot = bridge.plot(triangle(color=0xFF0000))
    bridge.show(plot)
    plot += triangle(color=0x0000FF, translation=[-1, 0, 0])
    plot.fetch_screenshot(only_canvas=True)
    bridge.pump(until=lambda: plot.screenshot)
    first = _picture(plot)
    bridge.pump()
    plot.fetch_screenshot(only_canvas=True)
    bridge.pump()

    assert np.abs(first - _picture(plot)).max() <= 8


def test_a_plot_opens_at_the_first_frame_of_its_camera_animation(bridge):
    for fit in (False, True):
        plot = bridge.plot(triangle())
        plot.camera_auto_fit = fit
        plot.camera_animation = {0: [3, -3, 1, 0, 0, 0, 0, 0, 1], 1: [0, -5, 2, 0, 0, 0, 0, 0, 1]}
        bridge.show(plot, "fit%d" % fit)
        position = bridge.js("return plot(arguments[0]).getWorld().camera.position.toArray()", "fit%d" % fit)

        assert position == pytest.approx([3, -3, 1], abs=1e-4)


def test_a_snapshot_of_the_page_loads_in_python(bridge):
    mesh = triangle(color=0x123456)
    mesh.vertices = {0: mesh.vertices, 1: mesh.vertices * 2}
    plot = bridge.plot(mesh)
    bridge.show(plot)
    data = bridge.js("var s = plot('view').getSnapshot(1); var t = ''; s.forEach(function (b) {"
                     " t += String.fromCharCode(b); }); return btoa(t);")
    loaded = k3d.plot()
    loaded.load_binary_snapshot(base64.b64decode(data))
    copy = loaded.objects[0]

    assert copy.color == 0x123456
    np.testing.assert_array_equal(copy.vertices["1"], mesh.vertices[1])
    np.testing.assert_array_equal(copy.indices, mesh.indices)
