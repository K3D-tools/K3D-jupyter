"""Depth peeling of one translucent object whose own faces overlap: each layer holds the nearest.

What a peeled layer keeps may not depend on the order the faces are listed in, nor on whether
they come as one object or as several.
"""
import numpy as np
import pytest

import k3d

from .live_edit import CAMERA, differing, image, ink, shot

BOX = [-1, 1, -1, 1, -1, 1]
AXIS = np.linspace(-1, 1, 10, dtype=np.float32)
FIELD = AXIS[None, None, :] + AXIS[None, :, None] + 0 * AXIS[:, None, None]
SLICE = {"color_map": [0, 1, 0, 0, 0.5, 0, 1, 0, 1, 0, 0, 1], "color_range": [-2, 2], "bounds": BOX}
PLANES = {"slice_x": 4, "slice_y": 5, "slice_z": 5}


def _peeled(*objects, camera=CAMERA):
    shot(*objects, screenshot_scale=0.35, depth_peels=6)
    pytest.plot.camera = list(camera)

    return image()


def test_the_planes_of_a_slice_object_peel_like_separate_slices():
    one = _peeled(k3d.volume_slice(FIELD, opacity=0.4, **PLANES, **SLICE))
    three = _peeled(*[k3d.volume_slice(FIELD, opacity=0.4, **{"slice_x": -1, "slice_y": -1, "slice_z": -1, axis: at},
                                       **SLICE) for axis, at in PLANES.items()])

    assert ink(one) > 1000
    assert differing(one, three, 12) < 0.01 * ink(one)


def test_a_slice_made_opaque_hides_what_is_behind():
    obj = k3d.volume_slice(FIELD, opacity=0.4, **PLANES, **SLICE)
    _peeled(obj)
    obj.opacity = 1.0
    live = image()

    assert differing(live, _peeled(k3d.volume_slice(FIELD, opacity=1.0, **PLANES, **SLICE)), 12) == 0


def test_a_surface_peels_like_the_same_mesh():
    n = 20
    axis = np.linspace(-1, 1, n)
    y, x = np.meshgrid(axis, axis, indexing="ij")
    height = (0.5 * np.sin(5 * x) * np.cos(2 * y)).astype(np.float32)
    vertices = np.stack([x, y, height], -1).reshape(-1, 3).astype(np.float32)
    at = np.arange(n * n).reshape(n, n)
    indices = np.concatenate([np.stack([at[:-1, :-1], at[:-1, 1:], at[1:, 1:]], -1).reshape(-1, 3),
                              np.stack([at[:-1, :-1], at[1:, 1:], at[1:, :-1]], -1).reshape(-1, 3)])
    look = {"color": 0xff3030, "opacity": 0.4, "flat_shading": False}

    for eye in ([3, -0.6, 0.5], [-3, 0.6, 0.5]):
        camera = [*eye, 0, 0, 0, 0, 0, 1]
        surface = _peeled(k3d.surface(height, bounds=BOX[:4], **look), camera=camera)
        mesh = _peeled(k3d.mesh(vertices, indices.astype(np.uint32), side="double", **look), camera=camera)

        assert ink(mesh) > 1000
        assert differing(surface, mesh, 16) < 0.05 * ink(mesh), eye


def test_crossing_thick_lines_peel_alike_in_either_order():
    points = np.array([[0.5, -1, 0], [0.5, 1, 0], [-0.5, 0, -1], [-0.5, 0, 1]], np.float32)
    colors = np.array([0xff0000, 0xff0000, 0xff, 0xff], np.uint32)
    first, second = (
        _peeled(k3d.lines(points, np.array(order, np.uint32), indices_type="segment", shader="thick", width=0.3,
                          colors=colors, opacity=0.4), camera=[4, 0, 0, 0, 0, 0, 0, 0, 1])
        for order in ([[0, 1], [2, 3]], [[2, 3], [0, 1]]))

    assert ink(first) > 1000
    assert differing(first, second, 12) == 0
