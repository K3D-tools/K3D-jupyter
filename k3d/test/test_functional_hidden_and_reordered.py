"""Hidden objects and the box of the scene, the order of side labels, what a mode or an edit tells."""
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
