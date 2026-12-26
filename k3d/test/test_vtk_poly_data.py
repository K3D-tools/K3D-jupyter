"""k3d.vtk_poly_data and helpers.contour against geometry worked out by hand."""
import numpy as np
import pytest

import k3d
from k3d.helpers import contour

pv = pytest.importorskip("pyvista")

SQUARE = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], np.float32)


@pytest.mark.parametrize("cells, values, expected", [
    ({"faces": [3, 0, 1, 2, 3, 0, 2, 3]}, [1, 2], [1, 2]),
    ({"lines": [2, 0, 1], "faces": [3, 0, 1, 2, 3, 0, 2, 3]}, [100, 1, 2], [1, 2]),
    ({"verts": [1, 0, 1, 1], "lines": [3, 0, 1, 2], "faces": [3, 0, 1, 2, 3, 0, 2, 3]}, [100, 101, 102, 1, 2], [1, 2]),
    # a quad is triangulated first, and so is the polyline
    ({"lines": [3, 0, 1, 2], "faces": [4, 0, 1, 2, 3]}, [100, 7], [7, 7]),
], ids=["faces", "lines", "verts_lines", "triangulated"])
def test_cell_colours_belong_to_the_polygons(cells, values, expected):
    data = pv.PolyData(SQUARE, **cells)
    data.cell_data["c"] = np.array(values, np.float32)

    mesh = k3d.vtk_poly_data(data, cell_color_attribute=("c", 0, 100))

    assert mesh.triangles_attribute.tolist() == expected
    assert len(mesh.indices) == len(expected)


@pytest.mark.parametrize("bounds", [[-1, 1, -1, 1, -1, 1], np.array([0, 2, 0, 4, 0, 8])], ids=["list", "array"])
def test_a_contour_lies_where_the_voxels_are_drawn(bounds):
    n = 20
    c = (np.arange(n) + 0.5) / n * 2 - 1
    z, y, x = np.meshgrid(c, c, c, indexing="ij")

    found = np.array(contour(-np.sqrt(x * x + y * y + z * z), bounds, [-0.5]).bounds).reshape(3, 2)

    low, high = np.asarray(bounds, float).reshape(3, 2).T
    np.testing.assert_allclose(found.mean(axis=1), (low + high) / 2, atol=1e-3 * (high - low).max())
    np.testing.assert_allclose(found[:, 1] - found[:, 0], (high - low) / 2, rtol=0.03)


def test_colours_from_an_array_of_vectors_are_refused():
    with pytest.raises(ValueError, match="3 components"):
        k3d.vtk_poly_data(pv.Sphere(), color_attribute=("Normals", -1, 1))
