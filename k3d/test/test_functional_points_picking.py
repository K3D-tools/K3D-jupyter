"""Point picking has to survive the trip from Python down to the raycaster.

The browser arms a cloud only when the object JSON carries a callback flag, and the pick
radius has to follow point_size - the billboard shader keeps it on the material, the mesh
shader in the instance scale on top of the icosahedron it bakes point_size into. None of
this was reachable from Python until Points grew the callback traits, so nothing exercised
either path.

The cloud has to be bigger than one BVH leaf. three-mesh-bvh sorts the index buffer it is built
on, so past a handful of points the slot a hit reports stops being the point number - and four
points never left their leaf, which is how a test asserting `index == i` stayed green.
"""

import numpy as np
import pytest

import k3d

from .plot_compare import prepare

# an 8x8 plane in z = 0, viewed straight down z: every point is a whole unit from its
# neighbours, so a ray aimed at one of them passes no other within the pick radius
POSITIONS = np.array([[x, y, 0] for y in range(8) for x in range(8)], dtype=np.float32)
CAMERA = [3.5, 3.5, 25.0, 3.5, 3.5, 0.0, 0.0, 1.0, 0.0]

# aim the raycaster dead centre at one point and report what the object hands back
PROBE = """
var world = K3DInstance.getWorld();
var index = arguments[0];
var obj = null;

world.K3DObjects.traverse(function (o) {
    if (o.interactions && obj === null) { obj = o; }
});

if (obj === null) {
    return {armed: false};
}

var v = obj.position.clone();

// the mesh shader instances one icosahedron, so its positions live in instanceMatrix
if (obj.isInstancedMesh) {
    var m = obj.instanceMatrix.array;
    v.set(m[index * 16 + 12], m[index * 16 + 13], m[index * 16 + 14]);
} else {
    var p = obj.geometry.attributes.position.array;
    v.set(p[index * 3], p[index * 3 + 1], p[index * 3 + 2]);
}

v.applyMatrix4(obj.matrixWorld);
v.project(world.camera);

world.raycaster.setFromCamera({x: v.x, y: v.y}, world.camera);

var hits = obj.interactions.intersect(world.raycaster);

return {armed: true, hits: hits.length, index: hits.length ? hits[0].index : null};
"""


def _probe(index):
    return pytest.headless.browser.execute_script(PROBE, index)


def _cloud(shader, callback=True):
    prepare()

    obj = k3d.points(POSITIONS, point_size=0.2, shader=shader)

    if callback:
        obj.click_callback = lambda params: None

    pytest.plot += obj
    # the shared default camera grazes the plane at three degrees, where a whole column of
    # points sits inside one pick radius along the ray
    pytest.plot.camera_auto_fit = False
    pytest.plot.camera = CAMERA
    pytest.headless.sync(hold_until_refreshed=True)

    return obj


@pytest.mark.parametrize("shader", ["3d", "mesh"])
def test_every_point_picks_itself(shader):
    """A radius wider than the points would keep returning whichever one is nearest the camera."""
    _cloud(shader)

    assert [_probe(i)["index"] for i in range(len(POSITIONS))] == list(range(len(POSITIONS)))


def test_callbacks_arm_and_disarm_picking():
    obj = _cloud("mesh", callback=False)
    assert _probe(0) == {"armed": False}

    obj.click_callback = lambda params: None
    pytest.headless.sync(hold_until_refreshed=True)
    assert _probe(0)["hits"] == 1

    obj.click_callback = None
    pytest.headless.sync(hold_until_refreshed=True)
    assert _probe(0) == {"armed": False}


def test_dropping_one_callback_keeps_the_other():
    obj = _cloud("3d")
    obj.hover_callback = lambda params: None
    pytest.headless.sync(hold_until_refreshed=True)

    obj.click_callback = None
    pytest.headless.sync(hold_until_refreshed=True)

    assert _probe(0)["hits"] == 1


def test_switching_shader_keeps_picking_armed():
    """Changing the shader swaps the loader, and the rebuilt object has to arm itself again."""
    obj = _cloud("3d")
    assert _probe(2)["index"] == 2

    obj.shader = "mesh"
    pytest.headless.sync(hold_until_refreshed=True)

    assert _probe(2)["index"] == 2


MIRRORED = np.diag([-1.0, 1.0, 1.0, 1.0]).astype(np.float32)
SQUEEZED = np.diag([1.0, 1.0, 0.01, 1.0]).astype(np.float32)
AIM = """
var world = K3DInstance.getWorld(), obj = K3DInstance.getObjectById(arguments[0]);
var v = obj.position.clone().fromArray(arguments[1]).project(world.camera);

world.raycaster.setFromCamera({x: v.x, y: v.y}, world.camera);

var hits = obj.interactions.intersect(world.raycaster);

return hits.length ? hits[0].index : null;
"""


@pytest.mark.parametrize("matrix", [MIRRORED, SQUEEZED], ids=["mirrored", "squeezed"])
@pytest.mark.parametrize("shader", ["3d", "mesh"])
def test_the_pick_radius_is_what_is_drawn_under_any_matrix(shader, matrix):
    """Averaging the signed scales gave a mirrored cloud three times the radius."""
    obj = _cloud(shader)
    obj.model_matrix = matrix
    camera = list(CAMERA)
    camera[0] = camera[3] = 3.5 * matrix[0, 0]
    pytest.plot.camera = camera
    pytest.headless.sync(hold_until_refreshed=True)

    def picked(offset):
        x, y, z = matrix[:3, :3] @ POSITIONS[27]
        return pytest.headless.browser.execute_script(AIM, obj.id, [float(x) + offset, float(y), float(z)])

    # a point of size 0.2 ends 0.1 from its centre
    assert [picked(0.08), picked(0.14)] == [27, None]


def test_a_point_larger_than_the_cloud_default_is_hit_at_its_edge():
    obj = _cloud("3d")
    sizes = np.full(len(POSITIONS), 0.1, np.float32)
    sizes[0] = 6.0
    obj.point_sizes = sizes
    pytest.headless.sync(hold_until_refreshed=True)

    # below the whole cloud, on the one big point alone
    assert pytest.headless.browser.execute_script(AIM, obj.id, [0.0, -2.5, 0.0]) == 0
