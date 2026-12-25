"""Voxels cut into chunks: a face or an outline on the border of two chunks is there once.

The surface area is known from the array; the picture is held against the same voxels as one grid.
"""
import numpy as np
import pytest

import k3d

from .live_edit import differing, ink, js, shot

BOX = [-1, 1, -1, 1, -1, 1]

AREA = """
var area = 0;

K3DInstance.getWorld().K3DObjects.traverse(function (mesh) {
    if (!mesh.geometry || !mesh.geometry.attributes.color || (mesh.material.userData || {}).outline) { return; }

    var p = mesh.geometry.attributes.position.array, i, a, b;

    for (i = 0; i < p.length; i += 9) {
        a = [p[i + 3] - p[i], p[i + 4] - p[i + 1], p[i + 5] - p[i + 2]];
        b = [p[i + 6] - p[i], p[i + 7] - p[i + 1], p[i + 8] - p[i + 2]];
        area += Math.hypot(a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]) / 2;
    }
});

return area;
"""


def _surface(voxels):
    """Faces between a filled and an empty voxel."""
    filled = np.pad(voxels > 0, 1).astype(int)

    return sum(np.abs(np.diff(filled, axis=axis)).sum() for axis in range(3))


def _chunks(voxels, size, keep_empty=False):
    chunks = []

    for key in np.ndindex(*[n // size for n in voxels.shape]):
        block = voxels[tuple(slice(k * size, (k + 1) * size) for k in key)]

        if keep_empty or block.any():
            chunks.append({"voxels": block.copy(), "coord": np.array(key[::-1], np.uint32) * size})

    return chunks


def _sparse(voxels):
    z, y, x = np.nonzero(voxels)

    return np.stack([x, y, z, voxels[z, y, x]], 1)


def _faces(obj, size):
    picture = shot(obj, screenshot_scale=0.5)

    return js(AREA) * size ** 2, picture


@pytest.mark.parametrize("opacity", [1.0, 0.5])
@pytest.mark.parametrize("keep_empty", [True, False])
def test_a_group_draws_each_face_on_a_border_once(opacity, keep_empty):
    slab = np.zeros((8, 8, 8), np.uint8)
    slab[2:6, 2:6, 2:4] = 1  # ends at the border of the chunks
    slab[2:4, 2:4, 4:6] = 2  # and goes on past a part of it
    look = {"bounds": BOX, "outlines": False, "opacity": opacity}
    _, dense = _faces(k3d.voxels(slab, **look), 8)
    area, picture = _faces(k3d.voxels_group([8] * 3, _chunks(slab, 4, keep_empty), **look), 8)
    # opaque, the face between two labels is left out; translucent, it is drawn
    expected = _surface(slab) + (4 if opacity < 1 else 0)

    assert area == pytest.approx(expected, abs=0.01)

    if opacity == 1:  # translucent chunks are blended in an order of their own
        assert differing(dense, picture, 12) < 0.02 * ink(dense)


@pytest.mark.parametrize("opacity", [1.0, 0.5])
def test_sparse_voxels_draw_each_face_on_a_border_once(opacity):
    slab = np.zeros((40, 40, 40), np.uint8)
    slab[4:36, 4:36, 16:32] = 1  # chunks are 32 voxels wide
    look = {"bounds": BOX, "outlines": False, "opacity": opacity}
    _, dense = _faces(k3d.voxels(slab, **look), 40)
    area, picture = _faces(k3d.sparse_voxels(_sparse(slab), [40] * 3, **look), 40)

    assert area == pytest.approx(_surface(slab), abs=0.1)
    assert differing(dense, picture, 12) < 0.02 * ink(dense)


def test_a_chunk_with_nothing_before_it_is_outlined_on_that_side_too():
    voxels = np.zeros((16, 16, 16), np.uint8)
    voxels[4:12, 4:12, 8:12] = 1
    voxels[4:8, 4:8, 8:12] = 2
    voxels[4:12, 4:12, 2:4] = 3
    dense = shot(k3d.voxels(voxels, bounds=BOX))
    group = shot(k3d.voxels_group([16] * 3, _chunks(voxels, 4), bounds=BOX))
    bare = shot(k3d.voxels(voxels, bounds=BOX, outlines=False))

    assert differing(dense, bare, 20) > 1000
    assert differing(dense, group, 20) < 20
