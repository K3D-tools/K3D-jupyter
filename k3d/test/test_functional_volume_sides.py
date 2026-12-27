"""camera_mode='volume_sides': three slices and a 3D view, on screen and in a screenshot alike."""
import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import k3d

from .plot_compare import prepare

CUBE = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                 [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]], np.uint32)


def _cube(half, color, **kwargs):
    corners = [[x, y, z] for x in (-half, half) for y in (-half, half) for z in (-half, half)]

    return k3d.mesh(np.array(corners, np.float32), CUBE, color=color, side="double", **kwargs)


def _render():
    data = pytest.headless.get_screenshot(True)

    return np.asarray(Image.open(BytesIO(data)).convert("RGB")).astype(int)


def _screen():
    """The frame the page shows, which a screenshot draws anew instead of reading."""
    width, height, data = pytest.headless.browser.execute_async_script("""
    var done = arguments[arguments.length - 1], world = K3DInstance.getWorld();

    world.render(true).then(function () {
        var target = world.frameTarget();

        return world.renderer.readRenderTargetPixelsAsync(target, 0, 0, target.width, target.height)
            .then(function (pixels) {
                var text = '';

                for (var i = 0; i < pixels.length; i += 8192) {
                    text += String.fromCharCode.apply(null, pixels.subarray(i, i + 8192));
                }

                done([target.width, target.height, btoa(text)]);
            });
    });
    """)
    pixels = np.frombuffer(base64.b64decode(data), np.uint8)
    # WebGPU pads rows to 256 bytes
    stride = pixels.size // height if pixels.size % height == 0 else -(-width * 4 // 256) * 256

    return np.array([pixels[y * stride:y * stride + width * 4] for y in range(height)]) \
        .reshape(height, width, 4)[..., :3].astype(int)


def _quadrants(image):
    """top left, bottom left, top right, bottom right - the order the controls number them in"""
    height, width = image.shape[0] // 2, image.shape[1] // 2

    return [image[:height, :width], image[height:, :width], image[:height, width:], image[height:, width:]]


@pytest.fixture
def sides():
    prepare()

    # a different value on each axis tells the slices apart
    z, y, x = np.mgrid[:12, :14, :16]
    volume = np.where(z == 6, 1, 0) + np.where(y == 7, 2, 0) + np.where(x == 8, 4, 0)
    cut = k3d.volume_slice(volume.astype(np.float32), slice_x=8, slice_y=7, slice_z=6, interpolation=0,
                           color_map=[0, 0, 0, 0, 0.5, 1, 0, 0, 1, 0, 0, 1], color_range=[0, 8],
                           bounds=[-1, 1] * 3)
    pytest.plot += cut
    pytest.plot.camera_auto_fit = True
    pytest.plot.camera_mode = "volume_sides"
    pytest.plot.slice_viewer_object_id = cut.id
    yield cut
    pytest.plot.slice_viewer_object_id = 0
    pytest.plot.camera_mode = "trackball"
    pytest.plot.camera_auto_fit = False
    pytest.headless.sync(hold_until_refreshed=True)


@pytest.mark.parametrize("steps", [1, 3])
def test_a_screenshot_holds_the_four_views(sides, steps):
    pytest.plot.rendering_steps = steps
    pytest.headless.sync(hold_until_refreshed=True)
    image = _render()
    slice_z, slice_y, slice_x, scene = _quadrants(image)
    pytest.plot.rendering_steps = 1

    # each slice alone in its quadrant: its centre is lit through, the 3D view leaves its corners
    drawn = [(np.abs(q - 255).max(axis=2) > 8).mean() for q in (slice_z, slice_y, slice_x, scene)]
    assert all(share > 0.3 for share in drawn[:3])
    assert 0.02 < drawn[3] < min(drawn[:3])

    for first, second in ((slice_z, slice_y), (slice_y, slice_x), (slice_z, slice_x)):
        assert (first != second).any()

    # and taking it leaves the plot as it was
    np.testing.assert_array_equal(_render(), image)


@pytest.mark.parametrize("draw", [_render, _screen], ids=["screenshot", "screen"])
def test_nearer_things_cover_farther_ones_in_the_3d_view(sides, draw):
    # the green cube sticks out of the red one towards the viewer
    pytest.plot += _cube(0.8, 0xFF0000)
    pytest.plot += _cube(0.3, 0x00FF00, translation=[0.45, -0.9, 0.45])
    pytest.headless.sync(hold_until_refreshed=True)

    scene = _quadrants(draw())[3]
    green = ((scene[..., 1] > 60) & (scene[..., 0] < 40)).sum()
    red = ((scene[..., 0] > 60) & (scene[..., 1] < 40)).sum()

    assert red > 0
    assert green > red / 3


def test_a_new_field_of_view_leaves_the_slices_their_size(sides):
    drawn = []

    for fov in (60, 25):
        pytest.plot.camera_fov = fov
        pytest.headless.sync(hold_until_refreshed=True)
        drawn.append([(np.abs(q - 255).max(axis=2) > 8).mean() for q in _quadrants(_render())[:3]])

    pytest.plot.camera_fov = 60

    assert min(drawn[0]) > 0.3
    assert drawn[1] == pytest.approx(drawn[0], rel=0.1)
