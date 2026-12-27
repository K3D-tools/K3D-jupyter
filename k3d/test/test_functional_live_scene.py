"""An edit of a live plot leaves the picture a fresh plot of the same objects gives.

The oracle is the fresh plot, not a reference image: the grid, the camera planes and the order of
transparent objects used to stay as they were before the edit.
"""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import k3d

from .plot_compare import prepare

VERTICES = np.random.RandomState(0).rand(60, 3).astype(np.float32)
INDICES = np.arange(60, dtype=np.uint32).reshape(-1, 3)


def _image():
    pytest.headless.sync(hold_until_refreshed=True)

    return np.asarray(Image.open(BytesIO(pytest.headless.get_screenshot(True))).convert("RGB")).astype(int)


def _different(a, b):
    return int((np.abs(a - b).max(axis=2) > 12).sum())


def _look_at(size):
    pytest.plot.camera = [2.2 * size, -2 * size, 1.5 * size, size / 2, size / 2, size / 2, 0, 0, 1]


def _mesh(size):
    mesh = k3d.mesh(VERTICES * size, INDICES, color=0x3366CC, side="double")
    pytest.plot += mesh

    return mesh


@pytest.mark.parametrize("before, after", [(1.0, 1000.0), (1000.0, 1.0), (1000.0, 0.01)])
def test_grid_and_camera_planes_follow_the_edit(before, after):
    prepare()
    pytest.plot.grid_visible = True
    mesh = _mesh(before)
    _image()

    mesh.vertices = VERTICES * after
    _look_at(after)
    live = _image()

    prepare()
    pytest.plot.grid_visible = True
    _mesh(after)
    _look_at(after)
    fresh = _image()

    # the mesh is on screen at all: its near plane used to be further than the whole scene
    assert (fresh[:, :, 2] - fresh[:, :, 0] > 40).sum() > 1000
    assert _different(live, fresh) == 0


def test_many_quick_edits_end_with_the_grid_of_the_last():
    prepare()
    pytest.plot.grid_visible = True
    mesh = _mesh(1.0)
    _image()

    for size in (3.0, 20.0, 0.1, 7.0, 50.0):
        mesh.vertices = VERTICES * size
        pytest.headless.sync()

    _look_at(50.0)
    live = _image()

    prepare()
    pytest.plot.grid_visible = True
    _mesh(50.0)
    _look_at(50.0)

    assert _different(live, _image()) == 0


def test_a_fixed_grid_stays():
    prepare()
    mesh = _mesh(1.0)
    _image()
    pytest.plot.grid_auto_fit = False
    pytest.headless.sync(hold_until_refreshed=True)
    script = "return K3DInstance.getWorld().camera.near"
    before = pytest.headless.browser.execute_script(script)

    mesh.vertices = VERTICES * 100
    pytest.headless.sync(hold_until_refreshed=True)

    assert pytest.headless.browser.execute_script(script) == before
    pytest.plot.grid_auto_fit = True


def _overlapping(text):
    label = k3d.texture_text(text, position=[0, 0, 0], color=0x0000FF, size=1.0)
    points = k3d.points(np.zeros((1, 3), np.float32), point_size=0.8, color=0xFF0000, opacity=0.5, shader="flat")

    return label, points


def test_a_rebuilt_object_keeps_its_place_in_the_drawing_order():
    def scene(text):
        prepare()
        label, points = _overlapping(text)
        pytest.plot += label
        pytest.plot += points
        pytest.plot.camera = [2, -3, 1.2, 0, 0, 0, 0, 0, 1]

        return label, _image()

    label, before = scene("aaa")
    label.text = "MMM"
    live = _image()
    _, fresh = scene("MMM")

    assert _different(before, fresh) > 100
    assert _different(live, fresh) == 0

    # hidden and shown again it is built anew as well
    label, _ = scene("MMM")
    label.visible = False
    _image()
    label.visible = True

    assert _different(_image(), fresh) == 0


@pytest.mark.parametrize("renderer", ["simple", "cinematic"])
def test_a_plot_smaller_than_the_compass_takes_a_screenshot(renderer):
    prepare()
    pytest.plot.renderer = renderer
    pytest.plot.cinematic_samples = 1
    pytest.plot.cinematic_bounces = 1
    _mesh(1.0)
    pytest.plot.axes_helper = 100
    pytest.headless.sync(hold_until_refreshed=True)
    sizes = pytest.headless.browser.execute_async_script("""
        const done = arguments[0];
        const world = K3DInstance.getWorld();
        const { renderer } = world;
        const { x, y } = renderer.getSize(world.camera.position.clone());
        const shot = ([w, h]) => {
            renderer.setSize(w, h, false);

            return world.renderOffScreen(w, h).then((layers) => layers.map((layer) => layer.length));
        };

        shot([128, 60])
            .then((first) => shot([60, 128]).then((second) => shot([40, 40]).then((third) => [first, second, third])))
            .catch(String)
            .then((result) => { renderer.setSize(x, y, false); done(result); });
    """)

    # the traced picture has its grid in it, the raster one brings it apart
    layers = 2 if renderer == "cinematic" else 3
    assert sizes == [[w * h * 4] * layers for w, h in ((128, 60), (60, 128), (40, 40))]


def test_an_empty_texture_text_has_a_texture():
    prepare()
    label = k3d.texture_text("", position=[0, 0, 0])
    pytest.plot += label
    pytest.headless.sync(hold_until_refreshed=True)

    size = pytest.headless.browser.execute_script("""
        const sprite = K3DInstance.getWorld().ObjectsById[arguments[0]].children[0];
        return sprite.material.map.image.width;""", label.id)

    assert size >= 1


@pytest.mark.parametrize("grid", [[-1, -1, -1, 1, 1, 1], [1, 1, 1, 1, 1, 1]])
def test_a_fixed_grid_does_not_cut_a_larger_scene(grid):
    prepare()
    pytest.plot.grid = grid
    pytest.plot.grid_visible = False
    corners = np.array(np.meshgrid([-20, 20], [-20, 20], [-20, 20]), np.float32).reshape(3, -1).T
    images = []

    for fit in (True, False):
        pytest.plot.grid_auto_fit = fit
        points = k3d.points(corners, point_size=6)
        pytest.plot += points
        _look_at(50.0)
        images.append(_image())
        pytest.plot -= points

    pytest.plot.grid_auto_fit = True
    pytest.plot.grid_visible = True

    assert _different(*images) == 0


@pytest.mark.parametrize("start", [(0, 0, 0), (1, 0, 0), (0, 0, 1)])
def test_growing_from_zero_does_not_turn(start):
    prepare()
    mesh = _mesh(1.0)
    mesh.model_matrix = {0: np.diag([*start, 1.0]), 1: np.eye(4)}
    pytest.headless.sync(hold_until_refreshed=True)
    pytest.plot.time = 0.6
    pytest.headless.sync(hold_until_refreshed=True)
    drawn = pytest.headless.browser.execute_script(
        "return Array.from(K3DInstance.getObjectById(arguments[0]).matrixWorld.elements)", mesh.id
    )
    pytest.plot.time = 0.0

    expected = np.diag([*(0.4 * np.array(start) + 0.6), 1.0])
    np.testing.assert_allclose(np.reshape(drawn, (4, 4)).T, expected, atol=1e-4)
