"""Ambient occlusion of the advanced renderer keeps its three buffers apart.

The composition of the peeled layers reads the AO of the surfaces (tAO), the AO of the volume
shells alone (tAOVol) and the prepass depth with the glow marker (tAODepth). three merges texture
nodes that hold the same texture when a shader is built into one binding, and the shader was built
on the first frame: an empty plot, a plot without a volume or a renderer without AO left all three
on one texture for good. Every surface in front of a volume then took the shell's occlusion - a
sphere over a pit of the medium came out as dark as the bottom of the pit.

A browser of its own: what is tested is what the first frame of a page leaves behind.
"""
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import k3d
from k3d.headless import get_headless_driver, k3d_remote

SIZE = 200
CAMERA = [0, -5, 0, 0, 0, 0, 0, 0, 1]
BOX = [-1, 1, -1, 1, -1, 1]
# in front of the medium, over the mouth of the well: nothing of the volume lies before it
STAR = np.array([[0, -1.4, 0]], np.float32)


def _medium():
    """A dense block with a well open towards the camera: the shell's AO is dark at its bottom."""
    z, y, x = np.mgrid[-1:1:32j, -1:1:32j, -1:1:32j]
    density = np.ones_like(x, dtype=np.float32)
    density[(x * x + z * z < 0.3 ** 2) & (y < 0.3)] = 0

    return k3d.volume(density, alpha_coef=50, color_range=[0, 1], bounds=BOX)


def _star(shader):
    return k3d.points(STAR, shader=shader, point_size=0.4, mesh_detail=4, color=0x3060FF)


class _Page:
    def __init__(self, **traits):
        self.plot = k3d.plot(grid_visible=False, camera_auto_fit=False, axes_helper=0, colorbar_object_id=0,
                             screenshot_scale=1.0, renderer="advanced", **traits)
        self.plot.camera = CAMERA
        self.remote = k3d_remote(self.plot, get_headless_driver(), width=SIZE, height=SIZE, port=0)

    def image(self):
        self.remote.sync(hold_until_refreshed=True)

        return np.asarray(Image.open(BytesIO(self.remote.get_screenshot())).convert("RGB")).astype(np.int16)

    def close(self):
        self.remote.close()


@pytest.fixture
def page():
    pages = []

    def make(**traits):
        pages.append(_Page(**traits))

        return pages[-1]

    yield make

    for one in pages:
        one.close()


def _centre(picture):
    half = SIZE // 2

    return picture[half - 4:half + 4, half - 4:half + 4].reshape(-1, 3).mean(0)


@pytest.mark.parametrize("shader", ["mesh", "3d"])
def test_a_point_before_a_volume_is_as_bright_as_without_it(page, shader):
    """The first frame is the empty plot, as in a notebook: the objects arrive afterwards."""
    alone = page(depth_peels=2)
    alone.image()
    alone.plot += _star(shader)
    expected = _centre(alone.image())

    both = page(depth_peels=2)
    both.image()
    both.plot += _star(shader)
    both.plot += _medium()
    found = _centre(both.image())

    assert expected[2] > 150, expected
    assert np.abs(found - expected).max() < 6, (found, expected)


def test_a_point_keeps_its_light_when_the_renderer_turns_advanced(page):
    """`simple` has no AO: the layers were composited once with the three buffers unset."""
    alone = page(depth_peels=2)
    alone.plot += _star("mesh")
    expected = _centre(alone.image())

    switched = page(depth_peels=2)
    switched.plot.renderer = "simple"
    switched.plot += _star("mesh")
    switched.plot += _medium()
    switched.image()
    switched.plot.renderer = "advanced"
    found = _centre(switched.image())

    assert np.abs(found - expected).max() < 6, (found, expected)


def test_a_volume_added_to_points_is_shaded_like_one_that_came_first(page):
    """Without peeling the overlay reads the same pair: built before the volume, it merged them."""
    pictures = []

    for order in ((_medium, lambda: _star("mesh")), (lambda: _star("mesh"), _medium)):
        one = page(depth_peels=0)

        for make in order:
            one.plot += make()
            picture = one.image()

        pictures.append(picture)

    first, second = pictures

    differing = int((np.abs(first - second).max(axis=2) > 6).sum())

    assert differing == 0
