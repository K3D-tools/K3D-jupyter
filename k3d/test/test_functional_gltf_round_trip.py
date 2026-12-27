"""What K3D exports as glTF, K3D reads back the same.

The export writes the scene the browser built; k3d.glb reads it into objects again. Geometry has
to survive bit for bit, and colours to the 8-bit step: glTF stores them linear, K3D keeps the
displayed value, and both directions convert.
"""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import k3d

from .plot_compare import prepare

VERTICES = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 1]], np.float32)
INDICES = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)


def _round_trip():
    return {obj.name: obj for obj in _read_back()}


def _read_back():
    pytest.headless.sync(hold_until_refreshed=True)

    return list(k3d.glb(pytest.headless.get_gltf()))


def _render():
    pytest.headless.sync(hold_until_refreshed=True)

    return np.asarray(Image.open(BytesIO(pytest.headless.get_screenshot(True))).convert("RGB")).astype(int)


def test_geometry_colour_and_placement_come_back():
    prepare()

    translation = [0.5, -1.0, 2.0]
    pytest.plot += k3d.mesh(VERTICES, INDICES, color=0x336699, flat_shading=False,
                            name="plain", translation=translation)
    pytest.plot += k3d.mesh(VERTICES, INDICES, colors=[0xFF0000, 0x00FF00, 0x0000FF, 0x808080],
                            flat_shading=False, name="coloured")

    back = _round_trip()

    plain = back["plain"]
    np.testing.assert_array_equal(plain.vertices, VERTICES)
    np.testing.assert_array_equal(plain.indices, INDICES)
    np.testing.assert_allclose(np.asarray(plain.model_matrix)[:3, 3], translation, atol=1e-6)
    assert plain.color == 0x336699

    coloured = back["coloured"]
    np.testing.assert_array_equal(coloured.colors, [0xFF0000, 0x00FF00, 0x0000FF, 0x808080])
    assert coloured.color == 0xFFFFFF


def test_material_values_come_back():
    prepare()

    pytest.plot += k3d.mesh(VERTICES, INDICES, color=0xC08040, roughness=0.25, metalness=0.75,
                            opacity=0.5, emissive=0x204060, side="double", name="material")

    material = _round_trip()["material"]

    assert material.color == 0xC08040
    assert material.emissive == 0x204060
    assert material.roughness == pytest.approx(0.25)
    assert material.metalness == pytest.approx(0.75)
    assert material.opacity == pytest.approx(0.5)
    assert material.side == "double"


def test_a_colormapped_mesh_comes_back_looking_the_same():
    prepare()

    mesh = k3d.mesh(VERTICES, INDICES, attribute=[0, 0.2, 0.7, 1], color_range=[0, 1], side="double",
                    color_map=k3d.matplotlib_color_maps.Viridis)
    pytest.plot += mesh
    exported = _render()
    back = _read_back()
    pytest.plot -= mesh

    for obj in back:
        pytest.plot += obj

    assert np.abs(_render() - exported).max() < 8


@pytest.mark.parametrize("coloured_by", ["color", "colors", "attribute", "opacities"])
def test_points_drawn_as_meshes_come_back_in_their_colours(coloured_by):
    prepare()

    positions = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    looks = {
        "color": ({"color": 0x336699}, {0x336699: 4}),
        "colors": ({"colors": [0xFF0000, 0x00FF00, 0xFF0000, 0x808080]},
                   {0xFF0000: 2, 0x00FF00: 1, 0x808080: 1}),
        "attribute": ({"attribute": [0, 0, 1, 1], "color_range": [0, 1],
                       "color_map": [0, 0, 0, 0, 1, 1, 1, 1]},
                      {0x000000: 2, 0xFFFFFF: 2}),
        "opacities": ({"color": 0x336699, "opacities": [1, 1, 0.5, 0.5]}, {0x336699: 4}),
    }[coloured_by]
    pytest.plot += k3d.points(positions, point_size=0.2, shader="mesh", **looks[0])

    back = _read_back()
    placed = np.array([np.asarray(obj.model_matrix)[:3, 3] for obj in back])
    colours = [obj.color for obj in back]

    assert {colour: colours.count(colour) for colour in set(colours)} == looks[1]
    np.testing.assert_allclose(placed[np.lexsort(placed.T)], positions[np.lexsort(positions.T)], atol=1e-6)

    if coloured_by == "opacities":
        assert sorted(obj.opacity for obj in back) == pytest.approx([0.5, 0.5, 1, 1])


def test_points_of_countless_colours_stay_a_file_one_can_open():
    """Every colour costs a node and a material, so past a limit near colours share one."""
    prepare()

    rng = np.random.default_rng(0)
    colors = rng.integers(0, 0xFFFFFF, 1000, dtype=np.uint32)
    pytest.plot += k3d.points(rng.random((1000, 3), np.float32), point_size=0.01, shader="mesh",
                              mesh_detail=0, colors=colors)

    back = _read_back()

    assert len(back) == 1000
    assert 100 < len({obj.color for obj in back}) <= 256


def test_the_model_stands_upright_in_the_file():
    prepare()
    # K3D's z up has to land on glTF's y up, whatever reads the file
    pytest.plot += k3d.points(np.array([[0, 0, 5]], np.float32), point_size=0.1, shader="mesh", name="top")
    pytest.headless.sync(hold_until_refreshed=True)
    (top,) = list(k3d.glb(pytest.headless.get_gltf(), up="z"))
    boxes = np.asarray(top.get_bounding_box(), float)

    np.testing.assert_allclose((boxes[0::2] + boxes[1::2]) / 2, [0, 5, 0], atol=1e-5)


def test_a_sheared_matrix_comes_back():
    prepare()

    matrix = np.array([[1, 0.7, 0, 0.5], [0, 1, 0, 0], [0, 0.3, 2, 0], [0, 0, 0, 1]], np.float32)
    pytest.plot += k3d.mesh(VERTICES, INDICES, name="sheared", model_matrix=matrix)

    np.testing.assert_allclose(_round_trip()["sheared"].model_matrix, matrix, atol=1e-5)


def test_a_wireframe_is_the_edges_of_its_triangles():
    prepare()

    pytest.plot += k3d.mesh(VERTICES, INDICES, name="wires", wireframe=True)
    wires = _round_trip()["wires"]

    assert wires.type == "Lines"
    edges = {tuple(sorted(map(int, edge))) for edge in np.asarray(wires.indices).reshape(-1, 2)}
    points = {tuple(np.round(np.asarray(wires.vertices).reshape(-1, 3)[i], 5)) for edge in edges for i in edge}
    assert len(edges) == 5
    assert points == {tuple(v) for v in VERTICES.tolist()}


def test_marching_cubes_keep_the_colours_of_their_attribute():
    prepare()

    z, y, x = np.mgrid[-1:1:12j, -1:1:12j, -1:1:12j].astype(np.float32)
    pytest.plot += k3d.marching_cubes(0.8 - np.sqrt(x * x + y * y + z * z), level=0.0, name="ball", attribute=x,
                                      color_range=[-1, 1], color_map=k3d.matplotlib_color_maps.Viridis,
                                      flat_shading=False)
    ball = _round_trip()["ball"]
    u = np.asarray(ball.uvs).reshape(-1, 2)[:, 0]
    across = np.asarray(ball.vertices).reshape(-1, 3)[:, 0]

    assert len(ball.texture) > 0
    assert np.corrcoef(u, across)[0, 1] > 0.99


def test_a_flat_mesh_carries_no_normals():
    prepare()

    facets = b"solid a\n" + b"".join(
        b"facet normal 0 0 0\nouter loop\n" + b"".join(b"vertex %f %f %f\n" % tuple(VERTICES[i]) for i in face)
        + b"endloop\nendfacet\n" for face in INDICES) + b"endsolid a\n"
    pytest.plot += k3d.stl(facets.decode(), name="stl")

    assert np.size(_round_trip()["stl"].normals) == 0
