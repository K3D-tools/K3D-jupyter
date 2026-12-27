"""The light on a volume and a mip in a turned or a longer box around the same data.

No reference image: the unturned cube is the reference.
"""
import numpy as np
import pytest

import k3d

from .live_edit import differing, ink
from .test_functional_field_light import BOX, KIND, _ball, _see


def _turn(axis, degrees):
    return np.array(k3d.transform(rotation=[np.radians(degrees), *axis]).model_matrix, np.float64)


@pytest.mark.parametrize("kind", ["volume", "mip"])
def test_a_turned_ball_is_lit_as_an_unturned_one(kind):
    pictures = []

    for degrees in (0, 100):
        obj = getattr(k3d, kind)(_ball(), **KIND[kind])
        obj.model_matrix = (_turn([0.8, 0.27, 0.53], degrees) @ np.diag([2, 2, 2, 1])).astype(np.float32)
        pictures.append(_see(obj, camera=[0, -4, 0, 0, 0, 0, 0, 0, 1]))

    assert differing(*pictures, 12) < 0.04 * ink(pictures[0])


@pytest.mark.parametrize("kind", ["volume", "mip"])
def test_a_longer_box_around_the_same_ball_changes_nothing(kind):
    tall = [-1, 1, -1, 1, -3, 3]
    cube = _see(getattr(k3d, kind)(_ball(), bounds=BOX, **KIND[kind]))
    long = _see(getattr(k3d, kind)(_ball((32, 32, 96), tall), bounds=tall, **{**KIND[kind], "samples": 256}))

    assert differing(cube, long, 16) < 0.05 * ink(cube)
