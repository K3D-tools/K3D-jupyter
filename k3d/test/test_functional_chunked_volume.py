"""A chunked volume draws what the same data draws as one dense array.

No reference image: the dense render of the object is the reference, taken a moment earlier with
the same camera. A difference is then a fault of the chunked path and of nothing else.
"""
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import k3d

from .plot_compare import prepare
from .test_chunked_volume import Source

CHUNK = 8


def _field(shape=(40, 48, 56)):
    """A lumpy ball that fades to zero well inside the box."""
    z, y, x = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]].astype(np.float32)
    c = np.array(shape, np.float32) / 2
    r = np.sqrt(((x - c[2]) / 0.9) ** 2 + (y - c[1]) ** 2 + ((z - c[0]) * 1.2) ** 2)
    field = np.maximum(0.0, 16.0 - r) + 2.0 * np.sin(x * 0.4) * np.cos(y * 0.3) * (r < 14)

    return np.maximum(field, 0.0).astype(np.float32)


def _chunks(dense, keep_empty=False):
    """The array cut into chunks; the ones holding nothing left out unless asked for."""
    source = Source(dense.shape, (CHUNK,) * 3, dense.dtype)

    for key in np.ndindex(*[int(np.ceil(s / CHUNK)) for s in dense.shape]):
        block = np.zeros((CHUNK,) * 3, dense.dtype)
        part = dense[key[0] * CHUNK:(key[0] + 1) * CHUNK, key[1] * CHUNK:(key[1] + 1) * CHUNK,
                     key[2] * CHUNK:(key[2] + 1) * CHUNK]
        block[:part.shape[0], :part.shape[1], :part.shape[2]] = part

        if keep_empty or block.any():
            source._grid[key] = block

    return source


def _render(build):
    prepare()

    pytest.plot.grid_visible = False
    pytest.plot.colorbar_object_id = -1
    pytest.plot += build()
    pytest.plot.camera = [1.4, -1.6, 1.2, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    pytest.headless.sync(hold_until_refreshed=True)

    return np.asarray(Image.open(BytesIO(pytest.headless.get_screenshot(True))).convert("RGB")).astype(np.int16)


def _differing(build_dense, build_chunked):
    """Pixels the two renders disagree on, and how many the object covers at all."""
    dense, chunked = _render(build_dense), _render(build_chunked)
    background = dense[0, 0]
    drawn = int((np.abs(dense - background).max(axis=2) > 8).sum())

    return int((np.abs(dense - chunked).max(axis=2) > 8).sum()), drawn


DENSE = _field()


@pytest.mark.parametrize("flat_shading", [True, False])
def test_marching_cubes_of_chunks_is_the_dense_surface(flat_shading):
    differing, drawn = _differing(
        lambda: k3d.marching_cubes(DENSE, level=4.0, flat_shading=flat_shading),
        lambda: k3d.marching_cubes(_chunks(DENSE), level=4.0, flat_shading=flat_shading),
    )

    assert drawn > 1000
    assert differing == 0


@pytest.mark.parametrize("flat_shading", [True, False])
@pytest.mark.parametrize("keep_empty", [True, False])
def test_marching_cubes_of_a_field_with_nothing_in_it_is_an_empty_surface(flat_shading, keep_empty):
    dense = np.zeros((16, 16, 16), np.float32)
    differing, _ = _differing(
        lambda: k3d.marching_cubes(dense, level=0.5, flat_shading=flat_shading),
        lambda: k3d.marching_cubes(_chunks(dense, keep_empty), level=0.5, flat_shading=flat_shading),
    )

    assert differing == 0
    # an object that failed to load draws nothing either, but is not in the scene
    assert pytest.headless.browser.execute_script("return K3DInstance.getWorld().K3DObjects.children.length") == 1


@pytest.mark.parametrize("interpolation", [0, 1])
def test_a_slice_of_chunks_is_the_dense_slice(interpolation):
    kwargs = {"slice_x": 28, "slice_y": 24, "slice_z": 20, "color_range": [0, 16], "interpolation": interpolation}
    differing, drawn = _differing(
        lambda: k3d.volume_slice(DENSE, **kwargs),
        lambda: k3d.volume_slice(_chunks(DENSE), **kwargs),
    )

    assert drawn > 10000
    # a filtered read may round a texel the other way; nothing more
    assert differing <= (0 if interpolation == 0 else 16)


def test_a_slice_of_byte_chunks_reads_in_the_units_of_the_data():
    scaled = DENSE * 10
    differing, drawn = _differing(
        lambda: k3d.volume_slice(scaled, slice_z=20, color_range=[0, 160]),
        lambda: k3d.volume_slice(_chunks(scaled.astype(np.uint8)), slice_z=20, color_range=[0, 160]),
    )

    assert drawn > 10000
    # the bytes are the floats rounded down, a step of the colormap at most
    assert differing <= 64


@pytest.mark.parametrize("factory", [k3d.mip, k3d.volume])
@pytest.mark.parametrize("keep_empty", [True, False])
def test_a_march_through_chunks_is_the_dense_march(factory, keep_empty):
    differing, drawn = _differing(
        lambda: factory(DENSE, color_range=[0, 16]),
        lambda: factory(_chunks(DENSE, keep_empty), color_range=[0, 16]),
    )

    assert drawn > 5000
    # each object draws its own jitter texture, so two marches differ by its grain
    assert differing <= drawn * 0.01
