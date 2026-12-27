"""Lights on a volume and a mip: where the highlight falls, wherever the camera is.

No reference image: a ball is lit the same from every side, so one render is held against another,
and against the same ball as a mesh.
"""
import numpy as np
import pytest

import k3d

from .live_edit import CAMERA, differing, image, ink
from .plot_compare import prepare

BOX = [-1, 1, -1, 1, -1, 1]
GREY = [0, 0.6, 0.6, 0.6, 1, 0.6, 0.6, 0.6]
KIND = {
    "volume": {"color_range": [0, 1], "color_map": GREY, "opacity_function": [0, 0, 0.3, 0, 0.35, 1, 1, 1],
                   "alpha_coef": 400, "samples": 128, "roughness": 1.0},
    "mip": {"color_range": [0, 1.1], "color_map": GREY, "opacity_function": [0, 0, 0.3, 0, 0.35, 1, 1, 1],
                "samples": 128, "roughness": 1.0},
}


def _grid(counts, box):
    """The coordinates of the voxel centres, as [z, y, x] arrays."""
    axes = [np.linspace(a, b, n, endpoint=False) + (b - a) / n / 2
            for n, a, b in zip(counts, box[::2], box[1::2])]

    return np.meshgrid(*axes[::-1], indexing="ij")


def _ball(counts=(32, 32, 32), box=BOX):
    z, y, x = _grid(counts, box)

    return (1.0 - np.sqrt(x * x + y * y + z * z)).astype(np.float32)


def _see(*objects, camera=CAMERA, **traits):
    prepare()

    look = {"grid_visible": False, "axes_helper": 0, "camera_auto_fit": False, "camera_fov": 30,
            "screenshot_scale": 0.2}

    for name, value in {**look, **traits}.items():
        setattr(pytest.plot, name, value)

    for obj in objects:
        pytest.plot += obj

    pytest.plot.camera = list(camera)

    return image()


def _bright_side(picture):
    """How far right of the middle of the ball its light lies, in radii."""
    light = picture.sum(axis=2).astype(float)
    y, x = np.indices(light.shape)
    cy, cx = (np.array(light.shape) - 1) / 2
    reach = 0.25 * light.shape[0]
    inside = (y - cy) ** 2 + (x - cx) ** 2 < reach ** 2
    weight = np.where(inside, light - light[inside].min(), 0)

    return (weight * (x - cx)).sum() / weight.sum() / reach


@pytest.mark.parametrize("kind", ["volume", "mip"])
def test_a_light_stays_in_the_world_when_the_camera_goes_round(kind):
    for camera_y, side in ((-4, 1), (4, -1)):
        picture = _see(getattr(k3d, kind)(_ball(), bounds=BOX, **KIND[kind]),
                       k3d.light("directional", position=[5, 0, 0], target=[0, 0, 0], intensity=3.0),
                       camera=[0, camera_y, 0, 0, 0, 0, 0, 0, 1], lighting=0.0)

        assert _bright_side(picture) * side > 0.1, camera_y


@pytest.mark.parametrize("kind", ["volume", "mip"])
def test_the_kit_lights_a_ball_the_same_from_every_side(kind):
    front, side = (_see(getattr(k3d, kind)(_ball(), bounds=BOX, **KIND[kind]),
                        camera=[*eye, 0, 0, 0, 0, 0, 1]) for eye in ([2, -3, 1.6], [-2, 3, -1.6]))

    assert ink(front) > 1000
    assert differing(front, side, 12) < 0.05 * ink(front)
