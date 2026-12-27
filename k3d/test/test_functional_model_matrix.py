"""model_matrix reaches the scene whole, whether the object is built with it or edited to it."""
import numpy as np
import pytest

import k3d

from .plot_compare import prepare

POINTS = np.array([[-1, 0, 0], [0, 0.5, 0.4], [1, -0.3, 0.1]], np.float32)
EDGES = np.array([[0, 1], [1, 2]], np.uint32)
VOXELS = np.ones((3, 3, 3), np.uint8)
FIELD = np.linspace(0, 1, 64, dtype=np.float32).reshape(4, 4, 4)
BOUNDS = [-1, 1, -1, 1, -1, 1]
STL = """solid a
facet normal 0 0 1
outer loop
vertex 0 0 0
vertex 1 0 0
vertex 0 1 0
endloop
endfacet
endsolid a"""

OBJECTS = {
    "points": lambda **kw: k3d.points(POINTS, point_size=0.2, **kw),
    "points_mesh": lambda **kw: k3d.points(POINTS, point_size=0.2, shader="mesh", **kw),
    "line": lambda **kw: k3d.line(POINTS, **kw),
    "line_thick": lambda **kw: k3d.line(POINTS, shader="thick", **kw),
    "line_mesh": lambda **kw: k3d.line(POINTS, shader="mesh", **kw),
    "lines": lambda **kw: k3d.lines(POINTS, EDGES, indices_type="segment", **kw),
    "lines_mesh": lambda **kw: k3d.lines(POINTS, EDGES, indices_type="segment", shader="mesh", **kw),
    "vectors": lambda **kw: k3d.vectors(POINTS, POINTS, **kw),
    "voxels": lambda **kw: k3d.voxels(VOXELS, **kw),
    "label": lambda **kw: k3d.label("a", POINTS[0], **kw),
    "light": lambda **kw: k3d.light("point", **kw),
    "vector_field": lambda **kw: k3d.vector_field(np.ones((2, 2, 2, 3), np.float32), **kw),
    "mesh": lambda **kw: k3d.mesh(POINTS, [[0, 1, 2]], **kw),
    "mesh_volume": lambda **kw: k3d.mesh(POINTS, [[0, 1, 2]], volume=FIELD, volume_bounds=BOUNDS, **kw),
    "stl": lambda **kw: k3d.stl(STL, **kw),
    "surface": lambda **kw: k3d.surface(FIELD[0], **kw),
    "marching_cubes": lambda **kw: k3d.marching_cubes(FIELD, level=0.5, **kw),
    "texture_data": lambda **kw: k3d.texture(attribute=FIELD[0], color_map=k3d.colormaps.basic_color_maps.Jet, **kw),
    "volume_slice": lambda **kw: k3d.volume_slice(FIELD, **kw),
}

# a march through a box: no shear, the rest of the matrix all the same
MARCHED = {
    "volume": lambda **kw: k3d.volume(FIELD, **kw),
    "mip": lambda **kw: k3d.mip(FIELD, **kw),
}

MATRICES = {
    "transform": [[0, -2, 0, 0.5], [1, 0, 0, 0.3], [0, 0, 0.5, -0.2], [0, 0, 0, 1]],
    "mirror": [[-1, 0, 0, 0.5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]],
    "shear": [[1, 0.7, 0, 0.5], [0, 1, 0, 0], [0.2, 0, 1, 0], [0, 0, 0, 1]],
    "flat": [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0.4], [0, 0, 0, 1]],
    "nothing": [[0, 0, 0, 0.1], [0, 0, 0, 0.2], [0, 0, 0, 0.3], [0, 0, 0, 1]],
}

WORLD = """
const object = K3DInstance.getObjectById(arguments[0]);

object.updateMatrixWorld(true);

return [object.matrixWorld.elements, object.initialPosition ? object.initialPosition.toArray() : [0, 0, 0],
        object.initialScale ? object.initialScale.toArray() : [1, 1, 1], object.matrixWorld.determinant()];
"""

DRAG = """
const object = K3DInstance.getObjectById(arguments[0]);
const captured = [];
const listener = K3DInstance.on(K3DInstance.events.OBJECT_CHANGE, (change) => captured.push(change));

object.transformControls.dispatchEvent({type: 'dragging-changed', value: true});
object.position.x += 1;
object.updateMatrixWorld();
object.transformControls.dispatchEvent({type: 'dragging-changed', value: false});
K3DInstance.off(K3DInstance.events.OBJECT_CHANGE, listener);

return Array.from(captured[0].value.data);
"""


def _js(script, obj):
    return pytest.headless.browser.execute_script(script, obj.id)


def _assert_placed(obj):
    elements, initial, scale, determinant = _js(WORLD, obj)
    offset = np.diag([*scale, 1.0])
    offset[:3, 3] = initial

    np.testing.assert_allclose(
        np.array(elements).reshape(4, 4).T, obj.model_matrix @ offset, atol=1e-5
    )
    # singular would be read back as "no scale" and give NaN normals
    assert determinant != 0


@pytest.mark.parametrize("name", [*OBJECTS, *MARCHED])
def test_built_and_edited_objects_get_the_whole_matrix(name):
    prepare()

    for kind, matrix in MATRICES.items():
        if name in MARCHED and kind == "shear":
            continue

        make = {**OBJECTS, **MARCHED}[name]
        matrix = np.array(matrix, np.float32)
        built = make(model_matrix=matrix)
        edited = make()

        pytest.plot += built
        pytest.plot += edited
        pytest.headless.sync(hold_until_refreshed=True)
        edited.model_matrix = matrix
        pytest.headless.sync(hold_until_refreshed=True)

        _assert_placed(built)
        _assert_placed(edited)

        # and back: a shear must not survive the matrix that had it
        built.model_matrix = np.eye(4, dtype=np.float32)
        pytest.headless.sync(hold_until_refreshed=True)
        _assert_placed(built)

        pytest.plot -= built
        pytest.plot -= edited


def test_dragging_a_sheared_object_keeps_the_shear():
    prepare()

    matrix = np.array(MATRICES["shear"], np.float32)
    points = OBJECTS["points"](model_matrix=matrix)

    pytest.plot += points
    pytest.headless.sync(hold_until_refreshed=True)
    pytest.headless.browser.execute_script("K3DInstance.setViewMode('manipulate');")

    try:
        moved = np.array(_js(DRAG, points)).reshape(4, 4)
    finally:
        pytest.headless.browser.execute_script("K3DInstance.setViewMode('view');")

    expected = matrix.copy()
    expected[0, 3] += 1
    np.testing.assert_allclose(moved, expected, atol=1e-5)


@pytest.mark.parametrize("kind", ["shear", "flat"])
def test_matrix_keyframes_blend_the_whole_matrix(kind):
    prepare()

    matrix = np.array(MATRICES[kind], np.float32)
    points = OBJECTS["points"](model_matrix={"0": matrix, "1": matrix})

    pytest.plot += points
    pytest.plot.time = 0.5
    pytest.headless.sync(hold_until_refreshed=True)

    elements = _js(WORLD, points)[0]
    np.testing.assert_allclose(np.array(elements).reshape(4, 4).T, matrix, atol=1e-5)
