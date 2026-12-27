"""glTF export has to be honest about what it can carry.

The format stores triangles and PBR materials, so an object whose shape only exists while its
shader runs - a ray-marched volume, a billboarded point, a line the vertex stage widens into a
ribbon - has no surface to hand over. Exporting its buffers anyway would ship a solid that looks
nothing like the render, so the exporter hides those objects for the duration of the parse. That
hiding, and the naming that goes with it, mutates the live scene and has to be undone afterwards.
"""

import base64
import json
import struct

import numpy as np
import pytest

import k3d

from .live_edit import differing, image, ink, shot
from .plot_compare import prepare

GLB_MAGIC = 0x46546C67
JSON_CHUNK = 0x4E4F534A

POSITIONS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.float32)
VERTICES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
INDICES = np.array([[0, 1, 2]], dtype=np.uint32)


def _document(blob):
    """Return the JSON chunk of a .glb, checking the container along the way."""
    magic, version, length = struct.unpack_from("<III", blob, 0)

    assert magic == GLB_MAGIC
    assert version == 2
    assert length == len(blob)

    offset = 12
    document = None

    while offset < length:
        chunk_length, chunk_type = struct.unpack_from("<II", blob, offset)
        offset += 8

        if chunk_type == JSON_CHUNK:
            document = json.loads(blob[offset:offset + chunk_length])

        offset += chunk_length

    assert document is not None

    return document


def _mesh_names(document):
    """Names of every node that actually carries geometry."""
    return {
        node["name"]
        for node in document.get("nodes", [])
        if node.get("mesh") is not None and node.get("name")
    }


def _export():
    pytest.headless.sync(hold_until_refreshed=True)

    return _document(pytest.headless.get_gltf())


def test_exports_geometry_and_skips_shader_only_objects():
    prepare()

    pytest.plot += k3d.mesh(VERTICES, INDICES, name="triangle")
    pytest.plot += k3d.points(POSITIONS, point_size=0.2, shader="mesh", name="spheres")
    pytest.plot += k3d.points(POSITIONS, point_size=0.2, shader="3d", name="billboards")
    pytest.plot += k3d.line(POSITIONS, width=0.1, shader="thick", name="ribbon")
    pytest.plot += k3d.volume(
        np.random.random((8, 8, 8)).astype(np.float32), name="cloud"
    )

    names = _mesh_names(_export())

    assert {"triangle", "spheres"} <= names
    assert names.isdisjoint({"billboards", "ribbon", "cloud"})


def test_exported_mesh_keeps_its_vertices():
    """A node in the file is worth nothing if the buffer behind it is empty."""
    prepare()

    pytest.plot += k3d.mesh(VERTICES, INDICES, name="triangle")

    document = _export()
    node = next(n for n in document["nodes"] if n.get("name") == "triangle")
    primitive = document["meshes"][node["mesh"]]["primitives"][0]

    assert document["accessors"][primitive["attributes"]["POSITION"]]["count"] == len(VERTICES)
    assert document["accessors"][primitive["indices"]]["count"] == INDICES.size


def test_export_leaves_the_scene_untouched():
    """Hiding and renaming happen on the live objects, so a failed restore is a visible bug."""
    prepare()

    pytest.plot += k3d.points(POSITIONS, point_size=0.2, shader="3d", name="billboards")
    pytest.plot += k3d.mesh(VERTICES, INDICES, name="triangle")

    probe = """
    var world = K3DInstance.getWorld();
    var state = [];

    world.K3DObjects.traverse(function (o) {
        if (o.isMesh || o.isLine || o.isPoints) { state.push([o.visible, o.name]); }
    });

    return state;
    """

    pytest.headless.sync(hold_until_refreshed=True)
    before = pytest.headless.browser.execute_script(probe)

    pytest.headless.get_gltf()

    assert pytest.headless.browser.execute_script(probe) == before


def test_dom_backed_objects_leave_nothing_behind():
    """A label keeps a stub line for its leader, which would export as a segment with no text."""
    prepare()

    pytest.plot += k3d.label("caption", name="caption")
    pytest.plot += k3d.texture_text("caption", name="billboard")

    document = _export()

    assert not [node for node in document.get("nodes", []) if node.get("mesh") is not None]


def test_hidden_objects_stay_out_of_the_export():
    prepare()

    hidden = k3d.mesh(VERTICES, INDICES, name="triangle")
    hidden.visible = False

    pytest.plot += hidden

    assert "triangle" not in _mesh_names(_export())


def test_what_cannot_be_exported_is_reported():
    """A scene of volumes alone produces an empty file, which needs saying out loud."""
    prepare()

    pytest.plot += k3d.volume(np.random.random((8, 8, 8)).astype(np.float32), name="cloud")
    pytest.plot += k3d.mesh(VERTICES, INDICES, name="triangle")
    pytest.headless.sync(hold_until_refreshed=True)

    warnings = pytest.headless.browser.execute_script(
        """
    window.__warnings = [];

    var original = console.warn;

    console.warn = function () {
        window.__warnings.push(Array.prototype.join.call(arguments, ' '));
        original.apply(console, arguments);
    };

    return K3DInstance.getGLTF().then(function () {
        console.warn = original;

        return window.__warnings;
    });
    """
    )

    assert any("cloud" in w for w in warnings)
    assert not any("triangle" in w for w in warnings)


def test_the_gui_offers_the_export():
    """The button is the only route to glTF for a snapshot, which has no kernel behind it."""
    prepare()
    pytest.headless.sync(hold_until_refreshed=True)

    names = pytest.headless.browser.execute_script(
        "return K3DInstance.gui.controllersRecursive().map(function (c) { return c._name; });"
    )

    assert "Export glTF" in names


OCTAHEDRON = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, -1, 0], [0, 0, -1]], np.float32)
SIDES = np.array([[0, 1, 2], [1, 3, 2], [3, 4, 2], [4, 0, 2], [1, 0, 5], [3, 1, 5], [4, 3, 5], [0, 4, 5]], np.uint32)
GRID = np.linspace(-1, 1, 12, dtype=np.float32)
Z, Y, X = np.meshgrid(GRID, GRID, GRID, indexing="ij")
# one white pixel
PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4//8/AAX+Av4N70a4AAAAAElFTkSuQmCC"
)
RAINBOW = {"color_map": k3d.matplotlib_color_maps.Jet, "color_range": [-1, 1]}


def _with_gap(points):
    points = np.array(points, np.float32)
    points[3] = np.nan

    return points


def _round_trip(obj, **settings):
    """The picture of an object, and of what its file reads back as."""
    before = shot(obj, **settings)
    blob = pytest.headless.get_gltf()
    group = k3d.glb(blob)
    pytest.plot -= obj
    pytest.plot += group
    after = image()

    return before, after, _document(blob), list(group)


@pytest.mark.parametrize("make", [
    lambda: k3d.mesh(OCTAHEDRON, SIDES, opacity=0.5, color=0xFF8000),
    lambda: k3d.marching_cubes(1 - np.sqrt(X * X + Y * Y + Z * Z), 0.3, opacity=0.5),
    lambda: k3d.mesh(OCTAHEDRON, SIDES, alpha_mode="blend", opacities=np.linspace(0.2, 1, 6, dtype=np.float32)),
], ids=["mesh", "marching_cubes", "blend"])
def test_transparency_is_exported_whatever_the_plot_peels(make):
    for peels in (0, 4):
        shot(make(), depth_peels=peels)

        assert [m.get("alphaMode") for m in _document(pytest.headless.get_gltf())["materials"]] == ["BLEND"]


def test_the_colour_of_glass_comes_back():
    glass = k3d.mesh(OCTAHEDRON, SIDES, color=0x808080, transmission=0.8, ior=1.4, thickness=0.3,
                     attenuation_color=0x808080, attenuation_distance=0.5)
    shot(glass)

    assert list(k3d.glb(pytest.headless.get_gltf()))[0].attenuation_color == 0x808080


@pytest.mark.parametrize("make", [
    lambda: k3d.line(_with_gap(np.random.RandomState(1).rand(8, 3)), shader="simple"),
    lambda: k3d.points(_with_gap(np.random.RandomState(1).rand(8, 3)), point_size=0.2, shader="mesh"),
    lambda: k3d.surface(np.where((X[0] > 0.2) & (Y[:, 0] > 0.2), np.nan, X[0] * Y[:, 0]).astype(np.float32),
                        flat_shading=False),
    lambda: k3d.mesh(_with_gap(OCTAHEDRON), SIDES, side="double", flat_shading=False),
    lambda: k3d.mesh(_with_gap(OCTAHEDRON), SIDES, wireframe=True),
], ids=["line", "points", "surface", "mesh", "wireframe"])
def test_a_gap_leaves_a_valid_file(make):
    drawn = shot(make())
    blob = pytest.headless.get_gltf()
    document = _document(blob)
    start = 12 + 8 + struct.unpack_from("<I", blob, 12)[0] + 8

    assert ink(drawn) > 100
    assert document["accessors"]

    for accessor in document["accessors"]:
        assert None not in accessor.get("min", []) + accessor.get("max", [])

        if accessor["componentType"] == 5126:
            view = document["bufferViews"][accessor["bufferView"]]
            data = blob[start + view.get("byteOffset", 0):][:view["byteLength"]]
            assert np.isfinite(np.frombuffer(data, np.float32)).all()


def test_a_mesh_with_a_gap_reads_back_as_drawn():
    before, after, _, _ = _round_trip(k3d.mesh(_with_gap(OCTAHEDRON), SIDES, side="double", color=0xFF8000))

    assert ink(before) > 1000
    assert differing(before, after, level=12) < 100


@pytest.mark.parametrize("make", [
    lambda: k3d.mesh(OCTAHEDRON, SIDES, side="back", color=0xFF8000),
    lambda: k3d.mesh(OCTAHEDRON, SIDES, side="back", color=0xFF8000, flat_shading=False),
    lambda: k3d.mesh(OCTAHEDRON, SIDES, triangles_attribute=np.linspace(-1, 1, 8, dtype=np.float32),
                     texture=PNG, texture_file_format="png",
                     uvs=OCTAHEDRON[:, :2], **RAINBOW),
], ids=["back", "back-smooth", "colormap-and-texture"])
def test_a_mesh_reads_back_as_drawn(make):
    before, after, document, _ = _round_trip(make())

    assert ink(before) > 1000
    assert differing(before, after, level=12) < 100
    assert not any("extras" in m for m in document["materials"])
