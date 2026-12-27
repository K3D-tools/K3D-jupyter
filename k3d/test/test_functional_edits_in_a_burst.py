"""Edits that meet a rebuild under way, and what a frame or an edit sends to the GPU."""
import numpy as np
import pytest

import k3d

from .live_edit import differing, image, ink, js, shot
from .plot_compare import prepare

PATH = np.array([[-0.8, -0.8, 0], [0.8, -0.8, 0], [0.8, 0.8, 0.5], [-0.8, 0.8, 0.5]], np.float32)
TRIANGLES = [[0, 1, 2], [0, 2, 3]]
RED_GREEN = np.array([0, 1, 0, 0, 1, 0, 1, 0], np.float32)
FADE = np.array([0, 0.2, 1, 1], np.float32)
CLOUD = np.random.default_rng(0).random((2000, 3)).astype(np.float32) - 0.5


def ones(value=1, n=4):
    return np.full((n, n, n), value, np.uint8)


TWICE = {
    "points": (lambda: k3d.points(PATH, point_size=0.5, shader="3d"), "shader", "flat"),
    "line": (lambda: k3d.line(PATH, width=0.1, shader="mesh"), "shader", "simple"),
    "voxels": (lambda: k3d.voxels(ones(), bounds=[-1, 1] * 3), "opacity", 0.5),
    "mesh": (lambda: k3d.mesh(PATH, TRIANGLES, side="double"), "slice_planes", [[1, 0, 0, 0]]),
    "texture": (lambda: k3d.texture(attribute=np.linspace(0, 1, 16).reshape(4, 4), color_map=RED_GREEN),
                "opacity_function", FADE),
}


@pytest.mark.parametrize("kind", TWICE)
def test_a_trait_set_there_and_back_leaves_the_object_as_it_was(bridge, kind):
    make, trait, other = TWICE[kind]
    obj = make()
    plot = bridge.plot(obj)
    bridge.show(plot)
    before = bridge.image()
    mine = getattr(obj, trait)
    setattr(obj, trait, other)
    setattr(obj, trait, mine)

    assert ink(before) > 500
    assert differing(bridge.image(), before) < 20

    obj.model_matrix = np.diag([0.5, 0.5, 0.5, 1]).astype(np.float32)
    assert differing(bridge.image(), before) > 200

    plot -= obj
    assert ink(bridge.image()) == 0
    assert bridge.errors() == []


def group(plot, *chunks, size=8, **kwargs):
    plot.voxel_chunks = list(chunks)

    return k3d.voxels_group([size] * 3, [], chunks_ids=[c.id for c in chunks], color_map=[0xFF0000, 0xFF00, 0xFF],
                            outlines=False, model_matrix=np.diag([2, 2, 2, 1]), **kwargs)


def as_a_new_view(bridge, plot):
    edited = bridge.image()
    bridge.show(plot, "other")

    return differing(edited, bridge.image("other"))


@pytest.mark.parametrize("edit", ["opacity", "visible"])
def test_a_chunk_edited_while_its_group_is_rebuilt(bridge, edit):
    first, second = k3d.voxel_chunk(ones(1), [0, 0, 0]), k3d.voxel_chunk(ones(2), [4, 0, 0])
    plot = bridge.plot()
    obj = group(plot, first, second)
    plot += obj
    bridge.show(plot)

    if edit == "opacity":
        obj.opacity = 0.5
    else:
        obj.visible = False
        obj.visible = True

    first.voxels = ones(3)

    assert as_a_new_view(bridge, plot) < 20


@pytest.mark.parametrize("grid", [True, False], ids=["grid", "no grid"])
def test_a_chunk_moved_away_takes_the_grid_and_the_camera_planes_along(bridge, grid):
    near, far = k3d.voxel_chunk(ones(1), [0, 0, 0]), k3d.voxel_chunk(ones(2), [4, 0, 0])
    plot = bridge.plot()
    plot.grid_visible = grid
    plot += group(plot, near, far, size=64)
    bridge.show(plot)
    reach = "return plot(arguments[0]).getWorld().camera.far"
    before = bridge.js(reach, "view")
    far.coord = np.array([60, 60, 60], np.uint32)
    bridge.pump()

    assert as_a_new_view(bridge, plot) < 20
    assert bridge.js(reach, "view") == pytest.approx(bridge.js(reach, "other"), rel=1e-6)
    assert bridge.js(reach, "view") > 1.2 * before


COUNT_UPLOADS = """
    const done = arguments[0], queue = GPUQueue.prototype, write = queue.writeBuffer;
    let bytes = 0;
    queue.writeBuffer = function (buffer, at, data, from, size) {
        bytes += size === undefined ? data.byteLength : size * (data.BYTES_PER_ELEMENT || 1);
        return write.apply(this, arguments);
    };
    const { camera } = K3DInstance.getWorld();
    camera.position.x += 0.01;
    Promise.resolve(K3DInstance.render(true)).then(() => new Promise((r) => setTimeout(r, 200))).then(() => {
        queue.writeBuffer = write;
        done(bytes);
    });
"""


@pytest.mark.parametrize("shader", ["dot", "3d", "mesh"])
def test_a_frame_of_a_moving_camera_sends_no_points(shader):
    if not js("return Boolean(navigator.gpu)"):
        pytest.skip("counted on WebGPU")

    shot(k3d.points(CLOUD, point_size=0.02, shader=shader, point_sizes=np.full(2000, 0.02, np.float32),
                    opacities=np.full(2000, 0.5, np.float32), mesh_detail=0))

    assert pytest.headless.browser.execute_async_script(COUNT_UPLOADS) < CLOUD.nbytes / 2


@pytest.mark.parametrize("shader", ["dot", "3d", "mesh"])
def test_edits_of_the_points_still_arrive(shader):
    def make(scale, size, opacity):
        return k3d.points(CLOUD * scale, point_size=0.05, shader=shader, mesh_detail=0,
                          point_sizes=np.full(2000, size, np.float32), opacities=np.full(2000, opacity, np.float32))

    fresh = shot(make(0.5, 0.05, 0.9))
    obj = make(1, 0.02, 0.3)
    shot(obj)
    obj.positions = CLOUD * np.float32(0.5)
    obj.point_sizes = np.full(2000, 0.05, np.float32)
    obj.opacities = np.full(2000, 0.9, np.float32)

    assert differing(image(), fresh) < 20


GRID = "return K3DInstance.getWorld().gridScene.children.map((o) => o.uuid).join()"
FAR = "return K3DInstance.getWorld().camera.far"


def test_a_hidden_grid_waits_until_it_is_shown():
    fresh = shot(k3d.mesh(PATH * 5, TRIANGLES, side="double"), grid_visible=True)
    reach = js(FAR)
    obj = k3d.mesh(PATH, TRIANGLES, side="double")
    shot(obj)
    lines = js(GRID)
    obj.vertices = PATH * 5
    image()

    assert js(GRID) == lines
    assert js(FAR) == pytest.approx(reach, rel=0.01)

    pytest.plot.grid_visible = True
    assert differing(image(), fresh) < 20


def test_edits_made_without_rendering_move_the_grid_once_rendering_is_back():
    fresh = shot(k3d.mesh(PATH * 5, TRIANGLES, side="double"), grid_visible=True)
    obj = k3d.mesh(PATH, TRIANGLES, side="double")
    shot(obj, grid_visible=True)

    try:
        pytest.plot.render_on_change = False
        pytest.headless.sync(hold_until_refreshed=True)
        obj.vertices = PATH * 5
        pytest.headless.sync(hold_until_refreshed=True)
    finally:
        pytest.plot.render_on_change = True

    assert differing(image(), fresh) < 20


@pytest.mark.parametrize("shader", ["simple", "thick"])
def test_a_colour_hidden_by_an_attribute_leaves_the_geometry(shader):
    prepare()
    obj = k3d.line(PATH, attribute=[0, 1, 0, 1], color_range=[0, 1], color_map=RED_GREEN, shader=shader, width=0.05)
    before = shot(obj)
    versions = ("const a = K3DInstance.getObjectById(arguments[0]).geometry.attributes;"
                "return Object.keys(a).map((name) => name + (a[name].data || a[name]).version)")
    sent = js(versions, obj.id)
    obj.color = 0x0000FF
    obj.colors = np.full(4, 0x0000FF, np.uint32)

    np.testing.assert_array_equal(image(), before)
    assert js(versions, obj.id) == sent
