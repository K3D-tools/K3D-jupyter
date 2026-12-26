"""What the tracer shows after a change equals what it shows of the same plot made anew."""
import numpy as np
import pytest

import k3d

from .live_edit import image, shot

TRIANGLE = np.array([[-1, 0, -1], [1, 0, -1], [0, 0.3, 1]], np.float32)
SETTINGS = {"renderer": "cinematic", "cinematic_samples": 2, "cinematic_bounces": 1, "cinematic_seed": 3}


def sky(channel):
    pixels = np.zeros((8, 16, 3), np.float32)
    pixels[..., channel] = 1

    return pixels


def scene(**settings):
    mesh = k3d.mesh(TRIANGLE, [[0, 1, 2]], color=0xFFFFFF, side="double")

    return shot(mesh, **SETTINGS, **settings)


def test_one_environment_map_replaces_another():
    first = scene(environment=sky(0))
    pytest.plot.environment = sky(1)
    second = image()

    assert np.abs(second - first).max() > 30
    np.testing.assert_array_equal(second, scene(environment=sky(1)))


def test_text_faces_the_camera_of_every_screenshot():
    shot(k3d.texture_text("HHH", position=[0, 0, 0], size=1, color=0), **SETTINGS)
    # a quarter turn: a text left as it was is seen edge on
    pytest.plot.camera = [3, 2, 0, 0, 0, 0, 0, 0, 1]
    picture = image()

    assert (picture.max(axis=2) < 60).sum() > 100
