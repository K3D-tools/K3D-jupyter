"""Objects where they are rarely tried: turned, far away, very small in value, too large, badly placed."""
import numpy as np
import pytest
from traitlets import TraitError

import k3d

from .live_edit import CAMERA, differing, image, ink, js, shot

GRID = np.linspace(-1, 1, 16, dtype=np.float32)
Z, Y, X = np.meshgrid(GRID, GRID, GRID, indexing="ij")
BALL = 1 - np.sqrt(X * X + Y * Y + Z * Z)
QUAD = np.array([[-1, 0, -1], [1, 0, -1], [1, 0.3, 1], [-1, 0, 1]], np.float32)
FACES = [[0, 1, 2], [0, 2, 3]]
WINDOW = {"color_map": k3d.matplotlib_color_maps.Viridis, "color_range": [0, 1]}
TURNED = {
    "straight": np.eye(3),
    "quarter": np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]]),
    "mirrored": np.diag([-1.0, 1, 1]),
    "scaled": np.array([[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1]]) @ np.diag([1.0, 2.0, 0.7]),
}

# the voxel under a point of the world
VOXEL = """
    const args = arguments;
    const world = K3DInstance.getWorld();
    const at = world.camera.position.clone().fromArray(args[0]).project(world.camera);
    const clicked = [];
    const id = K3DInstance.on(K3DInstance.events.VOXELS_CALLBACK,
        ({ coord }) => clicked.push(coord.x, coord.y, coord.z));
    K3DInstance.setViewMode('callback');
    K3DInstance.dispatch(K3DInstance.events.MOUSE_CLICK, { x: at.x, y: at.y });
    K3DInstance.off(K3DInstance.events.VOXELS_CALLBACK, id);
    K3DInstance.setViewMode('view');
    return clicked;
"""


@pytest.mark.parametrize("turn", list(TURNED))
def test_a_click_finds_the_voxel_under_it_however_the_object_is_turned(turn):
    matrix = np.eye(4)
    matrix[:3, :3] = TURNED[turn]
    obj = k3d.voxels(np.ones((3, 3, 3), np.uint8), bounds=[-0.5, 0.5] * 3,
                     model_matrix=matrix.astype(np.float32))
    shot(obj)
    camera = np.array(CAMERA[:3], float)
    local_camera = np.linalg.inv(matrix) @ [*camera, 1]
    axis = int(np.argmax(np.abs(local_camera[:3])))
    side = local_camera[axis] > 0

    for a in range(3):
        for b in range(3):
            voxel = np.insert([a, b], axis, 2 if side else 0)
            face = (voxel + 0.5) / 3 - 0.5
            face[axis] = 0.5 if side else -0.5
            point = (matrix @ [*face, 1])[:3]

            assert js(VOXEL, point.tolist()) == voxel.tolist()


FAR = np.array([5e5, 5e6, 100.0])


@pytest.mark.parametrize("renderer", ["simple", "advanced"])
@pytest.mark.parametrize("make", [
    lambda **kw: k3d.mesh(QUAD, FACES, side="double", **kw),
    lambda **kw: k3d.points(QUAD, point_size=0.4, shader="3d", **kw),
    lambda **kw: k3d.voxels(np.ones((3, 3, 3), np.uint8), bounds=[-0.5, 0.5] * 3, **kw),
    lambda **kw: k3d.volume(BALL, **WINDOW, **kw),
    lambda **kw: k3d.mip(BALL, **WINDOW, **kw),
], ids=["mesh", "points", "voxels", "volume", "mip"])
def test_a_scene_far_from_the_origin_looks_as_it_does_there(make, renderer):
    pictures = []
    for offset in (np.zeros(3), FAR):
        matrix = np.eye(4, dtype=np.float32)
        matrix[:3, 3] = offset
        shot(make(model_matrix=matrix), renderer=renderer)
        camera = np.array(CAMERA, float)
        camera[:3] += offset
        camera[3:6] += offset
        pytest.plot.camera = camera.tolist()
        pictures.append(image())

    assert ink(pictures[0]) > 1000
    assert differing(*pictures, level=25) < ink(pictures[0]) * 0.01


@pytest.mark.parametrize("factory", [k3d.volume, k3d.mip])
def test_the_light_of_a_volume_does_not_depend_on_its_units(factory):
    pictures = [shot(factory(BALL * unit, color_map=WINDOW["color_map"], color_range=[0, unit]))
                for unit in (1.0, 1e-9)]

    assert ink(pictures[0]) > 1000
    assert differing(*pictures) < 50


# a sharper edge between the two facets
RIDGE = np.array([[-1, 0, -1], [1, 1, -1], [1, 0, 1], [-1, 1, 1]], np.float32)


def stl(normal, color=False):
    header = (b"COLOR=" + bytes([255, 200, 60, 255]) if color else b"").ljust(80, b" ")
    data = header + np.uint32(len(FACES)).tobytes()
    for face in FACES:
        corners = RIDGE[face]
        up = np.cross(corners[1] - corners[0], corners[2] - corners[0])
        data += np.float32(up / np.linalg.norm(up) * normal).tobytes() + corners.tobytes()
        data += np.uint16(0x8000).tobytes()

    return data


def test_a_smooth_stl_is_the_smooth_mesh():
    smooth = shot(k3d.stl(stl(1), color=0x3366CC, flat_shading=False))
    mesh = shot(k3d.mesh(RIDGE, FACES, color=0x3366CC, flat_shading=False, side="double"))
    flat = shot(k3d.stl(stl(1), color=0x3366CC))

    assert differing(smooth, mesh) < 50
    assert differing(smooth, flat) > 1000


def test_a_coloured_stl_is_lit_without_normals_and_keeps_its_colours():
    expected = shot(k3d.stl(stl(1, color=True)))
    np.testing.assert_allclose(shot(k3d.stl(stl(0, color=True))), expected, atol=2)

    obj = k3d.stl(stl(1, color=True), color=0xFF0000)
    shot(obj)
    obj.color = 0x0000FF
    np.testing.assert_array_equal(image(), expected)


def bands(picture):
    rows = (np.abs(picture - picture[0, 0]).max(axis=2) > 60).any(axis=1).astype(int)

    return int((np.diff(rows) == 1).sum())


@pytest.mark.parametrize("lines", [1, 2, 3, 5, 9])
def test_a_text_shows_all_its_lines(lines):
    picture = shot(k3d.texture_text("\n".join("H" * lines), position=[0, 0, 0], color=0, size=2))

    assert bands(picture) == lines


@pytest.mark.parametrize("kwargs", [{"text": "W" * 300}, {"text": "a", "font_size": 9000}], ids=["long", "large"])
def test_a_text_larger_than_a_texture_leaves_the_plot(kwargs):
    mesh = k3d.mesh(QUAD, FACES, color=0xFF0000, side="double")
    alone = ink(shot(mesh))

    assert alone > 1000
    assert ink(shot(mesh, k3d.texture_text(position=[0, 0, 1.5], **kwargs))) > alone * 0.8


def test_a_label_nowhere_is_hidden_and_the_rest_drawn():
    mesh = k3d.mesh(QUAD, FACES, color=0xFF0000, side="double")
    alone = shot(mesh)

    np.testing.assert_array_equal(shot(mesh, k3d.label("a", [np.nan, 0, 0])), alone)
    with pytest.raises(TraitError):
        k3d.label("a", mode="static")


def test_a_voxel_group_takes_bool_and_leaves_the_dict():
    chunk = {"voxels": np.ones((3, 3, 3), bool), "coord": [0, 0, 0]}
    drawn = shot(k3d.voxels_group([3, 3, 3], [chunk]))

    assert ink(drawn) > 1000
    assert chunk["voxels"].dtype == bool
    assert chunk["coord"] == [0, 0, 0]
    np.testing.assert_array_equal(
        shot(k3d.voxels_group([3, 3, 3], [{**chunk, "voxels": np.ones((3, 3, 3), np.uint8)}])), drawn)


def test_voxels_outside_their_space_are_reported():
    with pytest.warns(UserWarning, match="outside space_size"):
        k3d.sparse_voxels([[4, 0, 0, 1]], [4, 4, 4])


def test_a_tube_that_turns_back_keeps_its_width():
    def tube(points):
        return k3d.line(points, shader="mesh", width=0.2, color=0xFF0000)

    there, back = [[-1, 0, 0], [1, 0, 0]], [[1, 0, 0], [-1, 0, 0.3]]
    whole = shot(tube(there + back[1:]))

    assert ink(whole) > 1000
    # the outline: the facets of the two tubes are turned otherwise
    drawn, apart = ((p != p[0, 0]).any(axis=2) for p in (whole, shot(tube(there), tube(back))))
    assert (drawn != apart).sum() < ink(whole) * 0.02
