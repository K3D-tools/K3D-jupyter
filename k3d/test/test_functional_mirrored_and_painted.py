"""Mirrored volumes, voxels after an edit in the page, chunks moved live: each against a plot made anew."""
import numpy as np
import pytest

import k3d

from .live_edit import differing, ink, js, shot

FIELD = np.zeros((10, 12, 14), np.float32)
FIELD[2:9, 1:6, 3:12] = 0.4
FIELD[5:9, 5:11, 8:13] = 1
WINDOW = {"color_map": k3d.matplotlib_color_maps.Jet, "color_range": [0, 1]}
COLORS = [0xFF0000, 0x00FF00, 0x0000FF]
PAINT = """
    const view = plot('view');
    const obj = view.getObjectById(arguments[0]);
    const [x, y, z] = arguments[1];
    obj.paint({ x, y, z }, 0);
    view.render();
"""


def cubes(seed, shape=(4, 4, 4)):
    return np.random.RandomState(seed).randint(1, 4, shape).astype(np.uint8)


@pytest.mark.parametrize("kwargs", [{}, {"shadow": "dynamic"}, "mip"], ids=["volume", "shadow", "mip"])
@pytest.mark.parametrize("axes", [(1,), (0, 1, 2)])
def test_a_mirrored_volume_is_the_volume_of_the_mirrored_data(axes, kwargs):
    factory, kwargs = (k3d.mip, {}) if kwargs == "mip" else (k3d.volume, kwargs)
    scale = np.array([2.0, 1.5, 1.8, 1.0], np.float32)
    mirrored = scale.copy()
    mirrored[list(axes)] *= -1
    js("window.randomMul = 0")

    try:
        flipped = np.flip(FIELD, [2 - a for a in axes]).copy()
        expected = shot(factory(flipped, model_matrix=np.diag(scale), samples=64, **WINDOW, **kwargs))
        picture = shot(factory(FIELD, model_matrix=np.diag(mirrored), samples=64, **WINDOW, **kwargs))
    finally:
        js("delete window.randomMul")

    assert ink(expected) > 1000
    assert differing(picture, expected, level=30) < ink(expected) * 0.02


def test_a_painted_group_comes_back_to_python(bridge):
    group = k3d.voxels_group([4, 4, 4], [{"voxels": cubes(1), "coord": [0, 0, 0]}], color_map=COLORS)
    bridge.show(bridge.plot(group))

    for count, z in enumerate((1, 2), 1):
        bridge.js(PAINT, group.id, [0, 0, z])
        group.fetch_data("voxels_group")
        bridge.pump()
        voxels = group.voxels_group[0]["voxels"]
        assert voxels.dtype == np.uint8
        assert np.count_nonzero(voxels == 0) == count
        assert voxels[z, 0, 0] == 0


def test_a_painted_chunk_keeps_its_tree_and_looks_like_a_fresh_one(bridge):
    painted, fresh = cubes(2, (6, 6, 6)), cubes(2, (6, 6, 6))
    fresh[5, 0, 3] = 0
    first, second = (k3d.voxels(v, color_map=COLORS, opacity=0.5, outlines=False) for v in (painted, fresh))
    bridge.show(bridge.plot(first))
    bridge.show(bridge.plot(second), "fresh")
    bridge.js(PAINT, first.id, [3, 0, 5])

    assert bridge.js("return Boolean(plot('view').getObjectById(arguments[0]).children"
                     ".find((c) => c.voxel).children[0].geometry.boundsTree)", first.id)
    expected = bridge.image("fresh")
    assert ink(expected) > 1000
    assert differing(bridge.image(), expected) < 50


def test_a_voxel_listed_twice_is_erased_for_good(bridge):
    rows = np.array([[0, 0, 0, 1], [1, 1, 1, 2], [0, 0, 0, 3], [2, 1, 0, 1]], np.uint16)
    voxels = k3d.sparse_voxels(rows, [3, 3, 3], color_map=COLORS)
    bridge.show(bridge.plot(voxels))
    bridge.js(PAINT, voxels.id, [0, 0, 0])
    voxels.fetch_data("sparse_voxels")
    bridge.pump()

    np.testing.assert_array_equal(voxels.sparse_voxels, rows[[1, 3]])


def chunks():
    return [k3d.voxel_chunk(cubes(1), [0, 4, 0]), k3d.voxel_chunk(cubes(2), [4, 4, 0]),
            k3d.voxel_chunk(cubes(3), [0, 0, 4])]


def grouped(bridge, parts, count, name):
    group = k3d.voxels_group([8, 8, 8], [{"voxels": cubes(9), "coord": [0, 0, 0]}],
                             chunks_ids=[c.id for c in parts[:count]], color_map=COLORS, outlines=False)
    plot = bridge.plot()
    plot.voxel_chunks = parts
    plot += group
    bridge.show(plot, name)

    return group


@pytest.mark.parametrize("edit", ["add", "remove", "move", "resize"])
def test_a_group_given_both_ways_follows_its_chunks(bridge, edit):
    live, fresh = chunks(), chunks()
    group = grouped(bridge, live, 2, "view")

    if edit == "move":
        live[1].coord = np.array([4, 0, 4], np.uint32)
        fresh[1] = k3d.voxel_chunk(cubes(2), [4, 0, 4])
    elif edit == "resize":
        live[1].voxels = cubes(7, (2, 3, 4))
        fresh[1] = k3d.voxel_chunk(cubes(7, (2, 3, 4)), [4, 4, 0])
    else:
        group.chunks_ids = [c.id for c in live[:3 if edit == "add" else 1]]

    bridge.pump()
    grouped(bridge, fresh, {"add": 3, "remove": 1}.get(edit, 2), "fresh")
    expected = bridge.image("fresh")

    assert ink(expected) > 1000
    assert differing(bridge.image(), expected) < 50


def test_a_dense_volume_replaces_chunks():
    parts = [{"data": np.ones((4, 4, 4), np.float32), "coord": [0, 0, 0]}]
    volume = k3d.volume(FIELD, **WINDOW)
    volume.chunks, volume.space_size = parts, np.array([8, 8, 8], np.uint32)
    shot(volume)
    volume.volume = FIELD[:, :, ::-1].copy()

    assert volume.chunks == []

    with pytest.warns(UserWarning, match="multiple of the size"):
        volume.chunks = [*parts, {"data": np.ones((4, 4, 4), np.float32), "coord": [5, 0, 0]}]


def test_marching_cubes_of_a_tiny_field_do_not_go_to_the_gpu():
    """A GPU may flush denormals to zero."""
    axis = np.linspace(-1, 1, 24, dtype=np.float32)
    ball = 1 - np.sqrt(sum(a * a for a in np.meshgrid(axis, axis, axis, indexing="ij")))
    expected = shot(k3d.marching_cubes(ball, 0.3))
    asked = js("return typeof K3DInstance.getWorld().renderer.backend.device")
    assert asked == "object"
    assert ink(expected) > 1000
    assert differing(shot(k3d.marching_cubes(ball * np.float32(1e-36), 0.3e-36)), expected, level=12) < 200
