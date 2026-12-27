"""One scene drawn two ways has to look the same: peeled or not, one shader or another, traced or not."""
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import k3d

from .plot_compare import prepare

OCTAHEDRON = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float32)
FACES = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], np.uint32)
WALL = np.array([[-1.5, 0.6, -1.5], [1.5, 0.6, -1.5], [1.5, 0.6, 1.5], [-1.5, 0.6, 1.5]], np.float32)


def _image():
    pytest.headless.sync(hold_until_refreshed=True)

    return np.asarray(Image.open(BytesIO(pytest.headless.get_screenshot(True))).convert("RGB")).astype(int)


def _differing(a, b, tolerance=12):
    return int((np.abs(a - b).max(axis=2) > tolerance).sum())


def _ink(image):
    return int((image.min(axis=2) < 200).sum())


@pytest.fixture
def scene():
    prepare()
    # the grid grows with the scene, which is not what is compared here
    pytest.plot.grid_visible = False
    pytest.plot.axes_helper = 0
    pytest.plot.camera_auto_fit = False
    pytest.plot.camera = [2, -3, 1.2, 0, 0, 0, 0, 0, 1]
    yield pytest.plot
    pytest.plot.grid_visible = True
    pytest.plot.depth_peels = 0
    pytest.plot.renderer = "simple"
    pytest.plot.camera_mode = "trackball"
    pytest.plot.camera_fov = 60
    pytest.plot.camera_animation = []
    pytest.headless.sync(hold_until_refreshed=True)


@pytest.mark.parametrize("renderer", ["simple", "advanced"])
def test_a_light_reaches_points_drawn_in_peels(scene, renderer):
    scene.renderer = renderer
    # peels first: a plain frame would leave its lights behind for them
    scene.depth_peels = 4
    scene += k3d.points(OCTAHEDRON, point_size=0.8, shader="3d", color=0x808080)
    dark = _image()
    scene += k3d.light("directional", position=[-3, -3, 3], intensity=4.0, color=0xFF0000)
    peeled = _image()
    scene.depth_peels = 0
    plain = _image()

    assert _differing(peeled, dark) > 1000
    assert _differing(plain, peeled) < 60


@pytest.mark.parametrize("shader", ["3d", "flat"])
def test_a_point_is_drawn_while_its_centre_is_out_of_view(scene, shader):
    ink = []
    # the picture ends 1.76 above the target
    scene.camera_fov = 20
    scene.camera = [0, -10, 0, 0, 0, 0, 0, 0, 1]

    for name in ("mesh", shader):
        points = k3d.points([[0, 0, 2.1]], point_size=2.0, shader=name, color=0, mesh_detail=4)
        scene += points
        ink.append(_ink(_image()))
        scene -= points

    assert ink[0] > 500
    assert ink[1] == pytest.approx(ink[0], rel=0.06)


def test_colours_of_triangles_leave_smooth_shading_smooth(scene):
    pictures = []

    for source in ({"triangles_attribute": np.full(8, 0.5)}, {"attribute": np.full(6, 0.5)}):
        mesh = k3d.mesh(OCTAHEDRON, FACES, flat_shading=False, color_range=[0, 1],
                        color_map=k3d.matplotlib_color_maps.Viridis, **source)
        scene += mesh
        pictures.append(_image())
        scene -= mesh

    assert _differing(*pictures) < 40


@pytest.mark.parametrize("nothing", [
    {"opacities": np.zeros(6), "alpha_mode": "mask"},
    {"opacities": np.zeros(6), "alpha_mode": "blend"},
    {"attribute": np.zeros(6), "color_range": [0, 1], "color_map": k3d.matplotlib_color_maps.Viridis,
     "opacity_function": [0, 0, 1, 0]},
], ids=["mask", "blend", "opacity_function"])
def test_a_mesh_nobody_sees_shades_nothing(scene, nothing):
    scene.renderer = "advanced"
    scene += k3d.mesh(WALL, [[0, 1, 2], [0, 2, 3]], color=0xDDDDDD, side="double")
    wall = _image()
    scene += k3d.mesh(OCTAHEDRON, FACES, **nothing)

    assert _differing(wall, _image(), 8) < 40


@pytest.mark.parametrize("make", [
    lambda matrix: k3d.points(OCTAHEDRON[:4] / 2, point_size=0.2, color=0, model_matrix=matrix),
    lambda matrix: k3d.line(OCTAHEDRON[[0, 2, 1]] / 2, width=0.12, shader="thick", color=0, model_matrix=matrix),
], ids=["points", "line"])
def test_a_matrix_scales_sizes_in_no_renderer(scene, make):
    double = np.diag([2.0, 2.0, 2.0, 1.0])
    scene += make(double)
    raster = _ink(_image())
    scene.cinematic_samples = 4
    scene.renderer = "cinematic"

    assert _ink(_image()) == pytest.approx(raster, rel=0.25)


LEADER = "return Array.from(K3DInstance.getWorld().ObjectsById[arguments[0]].positions);"
PLACE = """
var e = K3DInstance.getWorld().ObjectsById[arguments[0]].domElements[0];
return e.style.transform.match(/-?[0-9.]+px/g).slice(0, 2).map(parseFloat);
"""


def test_a_label_out_of_view_takes_its_leader_along(scene):
    label = k3d.label("a", position=[0.3, 0, 0], mode="local")
    scene += label
    _image()
    scene.camera = [2, -3, 1.2, 40, -3, 1.2, 0, 0, 1]
    _image()
    leader = pytest.headless.browser.execute_script(LEADER, label.id)

    assert leader[:3] == leader[3:]


def test_a_text_of_volume_sides_stands_in_the_quarter_of_the_scene(scene):
    text = k3d.text("a", position=[0, 0, 0], reference_point="lt")
    scene += text
    scene += k3d.mesh(OCTAHEDRON, FACES)
    scene.camera_mode = "volume_sides"
    _image()
    size = pytest.headless.browser.execute_script(
        "var w = K3DInstance.getWorld(); return [w.width, w.height];")

    # the camera looks at the text
    assert pytest.headless.browser.execute_script(PLACE, text.id) == pytest.approx(
        [0.75 * size[0], 0.75 * size[1]], abs=2)


@pytest.mark.parametrize("make", [k3d.text, k3d.label], ids=["text", "label"])
def test_the_grid_follows_a_text_that_moves(scene, make):
    text = make("a", position=[0, 0, 0])
    scene += k3d.mesh(OCTAHEDRON, FACES)
    scene += text
    _image()
    text.position = [5, 0, 0]
    _image()

    assert pytest.headless.browser.execute_script(
        "return K3DInstance.getSceneBoundingBox().max.x;") >= 5


@pytest.mark.parametrize("make", [k3d.text2d, k3d.label], ids=["text2d", "label"])
def test_an_empty_text_is_empty(scene, make):
    text = make("", position=[0.5, 0.5] if make is k3d.text2d else [0, 0, 0])
    scene += text
    _image()

    assert "KaTeX" not in pytest.headless.browser.execute_script(
        "return K3DInstance.getWorld().ObjectsById[arguments[0]].domElements[0].textContent;", text.id)


def test_an_added_object_leaves_the_camera_to_its_animation(scene):
    scene.camera_auto_fit = True
    scene.camera_animation = {0: [3, -3, 1, 0, 0, 0, 0, 0, 1], 1: [0, -5, 2, 0, 0, 0, 0, 0, 1]}
    _image()
    scene += k3d.mesh(OCTAHEDRON * 3, FACES)
    _image()

    assert pytest.headless.browser.execute_script(
        "return K3DInstance.getWorld().camera.position.toArray();") == pytest.approx([3, -3, 1], abs=1e-4)


@pytest.mark.parametrize("renderer", ["simple", "advanced"])
def test_a_point_is_lit_from_the_side_a_mesh_is(scene, renderer):
    scene.renderer = renderer
    scene.camera = [0, -3, 0, 0, 0, 0, 0, 0, 1]
    shades = []

    for shader in ("3d", "mesh"):
        points = k3d.points([[0, 0, 0]], point_size=2, shader=shader, mesh_detail=5, color=0x808080)
        scene += points
        image = _image().mean(axis=2)
        scene -= points
        rows, columns = np.nonzero(image < 250)
        middle = int(columns.mean())
        third = (rows.max() - rows.min()) // 3
        shades.append(image[rows.min() + third // 2, middle] - image[rows.max() - third // 2, middle])

    # brighter above than below, on both
    assert min(shades) > 5
