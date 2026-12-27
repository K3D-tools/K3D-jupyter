"""What a snapshot, a mask or a text brings that is not of the usual shape."""
import os

import numpy as np
import pytest

import k3d

from .live_edit import differing, ink, shot
from .plot_compare import prepare

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "snapshot_msgpack_lite.k3d")
TRIANGLE = np.array([[-1, 0, -1], [1, 0, -1], [0, 0, 1]], np.float32)
STL = """solid one
  facet normal 0 -1 0
    outer loop
      vertex -1 0 -1
      vertex 1 0 -1
      vertex 0 0 1
    endloop
  endfacet
endsolid one
"""


@pytest.mark.parametrize("indent", ["     ", "\n    ", "\n\n\t"])
def test_an_indented_stl_is_drawn(indent):
    plain = shot(k3d.stl(STL))

    assert ink(plain) > 500
    assert differing(shot(k3d.stl(indent + STL)), plain) == 0


def test_a_snapshot_loaded_back_restores_the_objects_edited_since():
    mesh = k3d.mesh(TRIANGLE, [[0, 1, 2]], color=0xFF0000, custom_data={"a": 1})
    gone = k3d.points(TRIANGLE)
    plot = k3d.plot()
    plot += mesh
    plot += gone
    saved = plot.get_binary_snapshot()
    mesh.color = 0x00FF00
    mesh.vertices = TRIANGLE * 2
    plot -= gone
    plot.load_binary_snapshot(saved)

    assert [o.id for o in plot.objects] == [mesh.id, gone.id]
    assert plot.objects[0] is mesh
    assert mesh.color == 0xFF0000
    np.testing.assert_array_equal(mesh.vertices, TRIANGLE)


def test_a_snapshot_of_an_old_browser_is_read_in_python():
    plot = k3d.plot()

    with open(FIXTURE, "rb") as f:
        plot.load_binary_snapshot(f.read())

    assert sorted(o.type for o in plot.objects) == ["Points", "Volume", "Voxels"]
    assert plot.camera_zoom_speed == k3d.plot().camera_zoom_speed


CUSTOM = [
    {"shape": [2, 3], "data": [1, 2]},
    {"shape": "circle", "n": [np.arange(4, dtype=np.float32)]},
    {"dtype": "float32", "shape": [1], "data": [1.5]},
    {"1": "a", "2": {"3": 4}},
    {"wide": np.array([10 ** 10, 1])},
]


def same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(same, a, b))

    return bool(np.array_equal(a, b))


@pytest.mark.parametrize("custom", CUSTOM, ids=["shape", "shape name", "dtype", "numbers", "wide"])
def test_custom_data_is_the_users_whatever_it_looks_like(bridge, custom):
    import base64

    plot = bridge.plot(k3d.mesh(TRIANGLE, [[0, 1, 2]], side="double", custom_data=custom))
    bridge.show(plot)
    assert ink(bridge.image()) > 500

    data = bridge.js("const bytes = new Uint8Array(plot('view').getSnapshot(9)); let s = '';"
                     "bytes.forEach((b) => { s += String.fromCharCode(b); }); return btoa(s);")

    for saved in (plot.get_binary_snapshot(), base64.b64decode(data)):
        loaded = k3d.plot()
        loaded.load_binary_snapshot(saved)
        assert same(custom, loaded.objects[0].custom_data)

    assert bridge.errors() == []


def test_a_snapshot_replaces_objects_the_page_named_itself():
    prepare()
    pytest.headless.sync(hold_until_refreshed=True)
    left = pytest.headless.browser.execute_async_script("""
        const done = arguments[0], ids = () => Object.keys(K3DInstance.getWorld().ObjectsListJson);
        const text = { type: 'Text2d', text: 'x', position: [0, 0], color: 0, size: 1, reference_point: 'lt' };
        K3DInstance.load({ objects: [text] }).then(() => {
            const before = ids().length;
            return K3DInstance.setSnapshot({ objects: [], chunkList: {} }).then(() => done([before, ids().length]));
        }).catch((e) => done(String(e)));
    """)

    assert left == [1, 0]


def test_masked_voxels_are_empty():
    data = np.ma.masked_equal(np.array([[[1, 2]]], np.uint8), 2)

    assert k3d.voxels(data).voxels.tolist() == [[[1, 0]]]
    assert k3d.voxel_chunk(data, [0, 0, 0]).voxels.tolist() == [[[1, 0]]]
    assert k3d.voxels_group([2, 1, 1], [{"voxels": data, "coord": [0, 0, 0]}]
                            ).voxels_group[0]["voxels"].tolist() == [[[1, 0]]]

    rows = np.ma.masked_equal(np.array([[0, 0, 0, 1], [1, 0, 0, 7]], np.uint16), 7)
    assert k3d.sparse_voxels(rows, [2, 1, 1]).sparse_voxels.tolist() == [[0, 0, 0, 1]]
