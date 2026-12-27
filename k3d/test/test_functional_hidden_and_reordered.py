"""Hidden objects and the box of the scene, the order of side labels, what a mode or an edit tells."""
import zlib

import numpy as np
import pytest

import k3d

from .live_edit import js
from .plot_compare import prepare

AWAY = {"translation": [6, 0, 0]}
TRIANGLE = np.array([[-0.5, 0, -0.5], [0.5, 0, -0.5], [0, 0, 0.5]], np.float32)
ONES = np.ones((2, 2, 2), np.uint8)
CHUNK = {"voxels": ONES, "coord": [0, 0, 0], "multiple": 1}

FAR = {
    "mesh": lambda: k3d.mesh(TRIANGLE, [[0, 1, 2]], **AWAY),
    "voxels": lambda: k3d.voxels(ONES, **AWAY),
    "sparse_voxels": lambda: k3d.sparse_voxels(np.array([[0, 0, 0, 1]], np.uint16), [2, 2, 2], **AWAY),
    "voxels_group": lambda: k3d.voxels_group([2, 2, 2], [CHUNK], **AWAY),
    "vectors": lambda: k3d.vectors([[0, 0, 0]], [[0, 0, 0.5]], **AWAY),
    "vector_field": lambda: k3d.vector_field(np.ones((2, 2, 2, 3), np.float32), **AWAY),
}


@pytest.mark.parametrize("hidden", [False, {"0": False, "1": True}], ids=["hidden", "hidden now"])
@pytest.mark.parametrize("kind", FAR)
def test_a_hidden_object_takes_no_room(kind, hidden):
    prepare()
    obj = FAR[kind]()
    obj.visible = hidden
    pytest.plot += k3d.mesh(TRIANGLE, [[0, 1, 2]])
    pytest.plot += obj
    pytest.headless.sync(hold_until_refreshed=True)
    reach = "return K3DInstance.getSceneBoundingBox().max.x"

    assert js(reach) == pytest.approx(0.5)

    obj.visible = True
    pytest.headless.sync(hold_until_refreshed=True)
    assert js(reach) > 5


def test_side_labels_keep_their_order_after_an_edit(bridge):
    labels = [k3d.label(text, position=at, mode="side", size=1.0)
              for text, at in (("one", [0.5, 0, 0.4]), ("two", [-0.4, 0.2, 0]), ("three", [0, 0, -0.5]))]
    plot = bridge.plot(*labels)
    bridge.show(plot)

    def order():
        bridge.image()

        return bridge.js("""
            return Array.from(plot('view').getWorld().overlayDOMNode.children)
                .filter((e) => /one|two|three/.test(e.textContent) && e.style.display !== 'none')
                .map((e) => [e.getBoundingClientRect().top, e.textContent.match(/one|two|three/)[0]])
                .sort((a, b) => a[0] - b[0]).map((e) => e[1])""")

    assert order() == ["one", "two", "three"]
    labels[0].color = 0xFF0000
    assert order() == ["one", "two", "three"]
    labels[1].visible = False
    assert order() == ["one", "three"]
    labels[1].visible = True
    assert order() == ["one", "two", "three"]


def test_python_hears_the_camera_the_volume_sides_fit(bridge):
    plot = bridge.plot(k3d.voxels(np.ones((8, 8, 8), np.uint8), bounds=[-1, 1] * 3))
    bridge.show(plot)
    plot.camera_mode = "volume_sides"
    bridge.pump()

    page = bridge.js("return plot('view').getWorld().controls.getCameraArray()")
    np.testing.assert_allclose(plot.camera, page, atol=1e-4)


VOLUME = np.random.RandomState(0).rand(10, 10, 10).astype(np.float32)
PAGE_CAMERA = "return plot('view').getWorld().controls.getCameraArray()"


def sliced(**kwargs):
    return k3d.volume_slice(VOLUME, slice_x=5, slice_y=5, slice_z=5, bounds=[-1, 1] * 3,
                            color_map=k3d.matplotlib_color_maps.Jet, **kwargs)


def test_python_hears_the_camera_the_volume_sides_start_with(bridge):
    slices = sliced()
    plot = bridge.plot(slices, slice_viewer_object_id=slices.id)
    bridge.show(plot)
    plot.camera_mode = "volume_sides"
    bridge.pump()
    bridge.image()
    bridge.pump()

    np.testing.assert_allclose(plot.camera, bridge.js(PAGE_CAMERA), atol=1e-4)


@pytest.mark.parametrize("opened_in", ["trackball", "slice_viewer"])
def test_leaving_the_slice_viewer_does_not_leave_the_scene_rolled(bridge, opened_in):
    slices = sliced()
    plot = bridge.plot(slices, slice_viewer_object_id=slices.id, camera_mode=opened_in)
    bridge.show(plot)

    for mode in ("slice_viewer", "trackball"):
        plot.camera_mode = mode
        bridge.pump()
        bridge.image()

    np.testing.assert_allclose(bridge.js(PAGE_CAMERA)[6:], [0, 0, 1], atol=1e-6)


def test_volume_sides_live_through_a_slice_that_opens_hidden(bridge):
    slices = sliced(visible=False)
    mesh = k3d.mesh(TRIANGLE, [[0, 1, 2]], side="double")
    plot = bridge.plot(slices, mesh, slice_viewer_object_id=slices.id, slice_viewer_mask_object_ids=[mesh.id],
                       camera_mode="volume_sides")
    bridge.show(plot)
    bridge.image()
    slices.visible = True
    before = bridge.image()

    assert bridge.errors() == []

    bridge.drag((350, 270), (420, 300))
    assert np.count_nonzero(before != bridge.image()) > 1000


@pytest.mark.parametrize("burst", [False, True])
def test_a_series_added_later_starts_at_the_time_python_has(bridge, burst):
    plot = bridge.plot(k3d.mesh(TRIANGLE, [[0, 1, 2]]))
    bridge.show(plot)

    for time in (1.0, 0.0):
        plot.time = time

        if not burst:
            bridge.pump()

    plot += k3d.mesh({"0": TRIANGLE, "1": TRIANGLE * np.float32(0.3)}, [[0, 1, 2]])
    bridge.pump()

    assert plot.time == bridge.js("return plot('view').parameters.time") == 0


def test_an_edit_in_a_page_without_the_object_model_reaches_python():
    from msgpack import ExtType, packb

    mesh = k3d.mesh(TRIANGLE, [[0, 1, 2]])
    plot = k3d.plot()
    plot += mesh
    moved = np.eye(4, dtype=np.float32)
    moved[0, 3] = 2
    # 0x12: a Uint8Array in the page's codec
    value = {"data": ExtType(0x12, moved.tobytes()), "dtype": "float32", "shape": [4, 4]}
    patch = zlib.compress(packb({"id": mesh.id, "key": "model_matrix", "value": value}))
    plot._handle_custom_msg({"msg_type": "object_change"}, [patch])

    np.testing.assert_array_equal(mesh.model_matrix, moved)


def test_the_panel_shows_an_edit_made_just_before_hiding(bridge):
    mesh = k3d.mesh(TRIANGLE, [[0, 1, 2]], metalness=0.0)
    plot = bridge.plot(mesh, menu_visibility=True)
    bridge.show(plot)
    bridge.js("""
        const k = plot('view'), json = k.getWorld().ObjectsListJson[arguments[0]];
        json.metalness = 1;
        k.reload(json, { metalness: 1 });
        json.visible = false;
        k.reload(json, { visible: false });""", mesh.id)
    bridge.pump()

    shown = bridge.js("return plot('view').gui_map[arguments[0]].controllersMap.metalness"
                      ".domElement.querySelector('input').value", mesh.id)
    assert float(shown) == 1
