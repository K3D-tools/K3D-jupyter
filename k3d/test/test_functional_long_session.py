"""What a session leaves behind: removed objects, closed views, toggled panels, edits sent too early."""
import atexit
import gc
import time
import weakref

import numpy as np
import pytest

import k3d
from k3d.headless import k3d_remote

from .live_edit import image, js, shot

FIELD = np.random.default_rng(0).random((8, 8, 8)).astype(np.float32)
CLOUD = np.random.default_rng(1).random((20, 3)).astype(np.float32) - 0.5
VERTICES = np.array([[-1, 0, -1], [1, 0, -1], [0, 0, 1]], np.float32)
COLORS = {"color_map": k3d.matplotlib_color_maps.Viridis, "color_range": [0, 1]}


@pytest.mark.parametrize("make", [
    lambda: k3d.volume(FIELD, **COLORS),
    lambda: k3d.mip(FIELD, **COLORS),
    lambda: k3d.points(CLOUD, point_size=0.2, shader="3d"),
], ids=["volume", "mip", "points"])
def test_the_depth_material_of_a_removed_object_is_freed(make):
    obj = make()
    shot(obj, renderer="advanced")
    found = js("""
        window.freed = 0;
        let found = 0;
        K3DInstance.getObjectById(arguments[0]).traverse((o) => {
            if (o.userData.k3dAODepthMaterial) {
                found += 1;
                o.userData.k3dAODepthMaterial.addEventListener('dispose', () => { window.freed += 1; });
            }
        });
        return found;
    """, obj.id)
    pytest.plot -= obj
    image()

    assert found > 0
    assert js("return window.freed") == found


def test_a_closed_cinematic_view_is_let_go(bridge):
    plot = bridge.plot(k3d.mesh(VERTICES, [[0, 1, 2]]), renderer="cinematic",
                       cinematic_samples=1, cinematic_bounces=1)
    plot.height = 40
    bridge.js("window.seen = []")

    for name in ("one", "two"):
        bridge.show(plot, name)
        bridge.js("window.seen.push(new WeakRef(plot(arguments[0])))", name)
        bridge.pump(quiet=1)
        bridge.hide(name)

    alive = [True, True]
    deadline = time.time() + 30
    while alive[0] and time.time() < deadline:
        bridge.browser.execute_cdp_cmd("HeapProfiler.collectGarbage", {})
        time.sleep(0.2)
        alive = bridge.js("return window.seen.map((r) => Boolean(r.deref()))")

    # the page may keep the last one: that does not grow
    assert not alive[0]
    assert bridge.errors() == []


def test_an_edit_sent_while_the_object_loads_is_not_lost():
    axis = np.linspace(-1, 1, 50, dtype=np.float32)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    shot()

    for _ in range(3):
        obj = k3d.marching_cubes(x * x + y * y + z * z, 0.5, color=0xFF0000)
        pytest.plot += obj
        pytest.headless.sync()
        obj.color = 0x0000FF
        pytest.headless.sync()
        time.sleep(0.5)
        picture = image()

        assert (picture[..., 2] > picture[..., 0] + 60).sum() > 500
        assert (picture[..., 0] > picture[..., 2] + 60).sum() == 0
        pytest.plot -= obj


@pytest.mark.parametrize("renderer", ["simple", "advanced"])
def test_objects_loading_together_all_get_a_gizmo(renderer):
    pytest.headless.browser.get_log("browser")
    mesh = k3d.mesh(VERTICES, [[0, 1, 2]], model_matrix=np.eye(4))
    points = k3d.points(CLOUD, point_size=0.2, shader="3d", model_matrix=np.eye(4))
    shot(mesh, points, mode="manipulate", renderer=renderer)

    gizmos = "return K3DInstance.getWorld().K3DObjects.children.map((o) => Boolean(o.transformControls))"
    assert js(gizmos) == [True] * 2
    errors = [entry["message"] for entry in pytest.headless.browser.get_log("browser") if entry["level"] == "SEVERE"]
    assert [message for message in errors if "favicon" not in message] == []


DROP = """
    const text = 'solid a\\nfacet normal 0 0 1\\nouter loop\\nvertex 0 0 0\\nvertex 1 0 0\\nvertex 0 1 0\\n'
        + 'endloop\\nendfacet\\nendsolid a\\n';
    const files = new DataTransfer();
    files.items.add(new File([text], 'a.stl'));
    plot('view').getWorld().targetDOMNode
        .dispatchEvent(new DragEvent('drop', { dataTransfer: files, cancelable: true }));
"""


def test_a_file_dropped_after_the_menu_came_back_is_loaded_once(bridge):
    plot = bridge.plot(k3d.mesh(VERTICES, [[0, 1, 2]]))
    bridge.show(plot)
    for _ in range(3):
        plot.menu_visibility = False
        bridge.pump()
        plot.menu_visibility = True
        bridge.pump()

    count = "return Object.keys(plot('view').getWorld().ObjectsListJson).length"
    before = bridge.js(count)
    bridge.js(DROP)
    bridge.pump(quiet=0.8)

    assert bridge.js(count) == before + 1


def test_a_closed_transfer_function_editor_stops_listening(bridge):
    editor = k3d.transfer_function_editor()
    listeners = "return models[arguments[0]].listeners.length"
    bridge._exchange()
    before = bridge.js(listeners, editor.comm.comm_id)
    bridge.js("show(arguments[0], 'editor')", editor.comm.comm_id)
    bridge.pump()
    assert bridge.js(listeners, editor.comm.comm_id) > before

    bridge.js("""
        window.removed = 0;
        const remove = window.removeEventListener;
        window.removeEventListener = function (type, ...rest) {
            window.removed += type === 'resize';
            return remove.call(this, type, ...rest);
        };
    """)
    bridge.hide("editor")

    assert bridge.js("delete window.removeEventListener; return window.removed") == 1
    assert bridge.js(listeners, editor.comm.comm_id) == before


def test_a_closed_remote_is_not_kept_for_the_end_of_the_process():
    remote = k3d_remote.__new__(k3d_remote)
    remote.server = remote.browser = None
    atexit.register(remote.close)
    gone = weakref.ref(remote)
    remote.close()
    del remote
    gc.collect()

    assert gone() is None
