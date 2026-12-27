"""Marching cubes of a field whose spacings are given in tiny or huge units."""
import numpy as np
import pytest

import k3d

from .live_edit import differing, ink, shot

BOX = [-1, 1, -1, 1, -1, 1]


@pytest.mark.parametrize("spacing", [1e-6, 1e-5, 1e-3, 1e5])
def test_the_unit_of_the_spacings_does_not_matter(spacing):
    axis = np.linspace(-1, 1, 20)
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    field = (np.sqrt(x * x + y * y + z * z) - 0.7).astype(np.float32)
    steps = np.full(19, spacing, np.float32)
    look = {"flat_shading": False, "bounds": BOX}
    plain = shot(k3d.marching_cubes(field, 0.0, **look), screenshot_scale=0.5)
    spaced = shot(k3d.marching_cubes(field, 0.0, spacings_x=steps, spacings_y=steps, spacings_z=steps, **look),
                  screenshot_scale=0.5)

    assert ink(plain) > 1000
    assert differing(plain, spaced, 12) < 0.01 * ink(plain)
