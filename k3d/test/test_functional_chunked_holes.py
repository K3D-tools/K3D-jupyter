"""What a chunked volume draws where it has no chunk, a hole, a mask or a clipping plane.

The dense render of the same data is the reference.
"""
import numpy as np
import pytest

import k3d
from k3d.chunked import chunked_traits

from .live_edit import differing, ink, shot
from .test_chunked_volume import Source

BOX = [-1, 1, -1, 1, -1, 1]
MAP = [0, 0, 0, 1, 0.5, 0, 1, 0, 1, 1, 0, 0]


def _ball(n=16):
    z, y, x = np.indices((n,) * 3) * (2 / n) - 1 + 1 / n

    return (1.1 - np.sqrt(x * x + y * y + z * z)).astype(np.float32)


def _chunked(dense, fill, size=8):
    source = Source(dense.shape, (size,) * 3, dense.dtype, fill)

    for key in np.ndindex(*[n // size for n in dense.shape]):
        block = dense[tuple(slice(k * size, (k + 1) * size) for k in key)]

        if not (block == fill).all():
            source.set_chunk(key, block)

    return source


def _pair(kind, dense, fill, clipping_planes=(), **kwargs):
    """The dense and the chunked picture."""
    return [shot(getattr(k3d, kind)(volume, bounds=BOX, color_map=MAP, samples=64, **kwargs),
                 screenshot_scale=0.35, clipping_planes=list(clipping_planes))
            for volume in (dense, _chunked(dense, fill))]


@pytest.mark.parametrize("dtype", [np.float32, np.float16])
@pytest.mark.parametrize("kind", ["volume", "mip"])
def test_a_hole_is_no_data_under_a_reversed_range(kind, dtype):
    data = _ball()
    data[:, 12:, :] = -1
    data[:, :, :7] = np.nan  # the chunks at x < 8 keep one plane of data
    dense, chunked = _pair(kind, data.astype(dtype), -1.0, color_range=[1.1, 0])

    assert ink(dense) > 1000
    # filtering reaches half a voxel further into a hole of the dense texture than of the atlas
    assert abs(ink(dense) - ink(chunked)) < 0.12 * ink(dense)


def test_a_chunk_of_nothing_but_holes_is_no_data_either():
    data = _ball()
    data[:, :, :8] = np.nan
    dense, chunked = _pair("volume", data, -1.0, color_range=[1.1, 0])

    assert abs(ink(dense) - ink(chunked)) < 0.12 * ink(dense)


@pytest.mark.parametrize("plane", [[1, 0, 0, -0.2], [-1, 0.2, 0, 0.1]])
def test_a_plane_cuts_the_fill_of_a_mip_where_it_cuts_the_data(plane):
    data = _ball() - 3
    data[:8] = 0
    dense, chunked = _pair("mip", data, 0.0, [plane], color_range=[-3, 0.5])

    assert ink(dense) > 1000
    assert abs(ink(dense) - ink(chunked)) < 0.01 * ink(dense)


def test_a_mask_hides_the_fill_of_a_mip():
    data = np.zeros((16,) * 3, np.float32)
    data[:8] = -5
    data[:8, 4:12, 4:12] = -2
    dense, chunked = _pair("mip", data, 0.0, color_range=[-6, 0],
                           mask=(data == 0).astype(np.uint8), mask_opacities=[1, 0])

    assert ink(dense) > 1000
    assert differing(dense, chunked, 20) < 0.05 * ink(dense)


@pytest.mark.parametrize("dtype, fill, wire", [
    (np.uint8, -1, np.float32), (np.uint8, 300, np.float32), (np.int16, 0.5, np.float32),
    (np.float16, 1e6, np.float32),
    (np.bool_, 2, np.uint8), (np.uint8, 255, np.uint8), (np.int16, -1, np.int16), (np.float16, 0.1, np.float16),
])
def test_chunks_travel_in_a_dtype_that_holds_their_fill_value(dtype, fill, wire):
    source = Source((4, 4, 4), dtype=dtype, fill_value=fill)
    source.set_chunk((0, 0, 0), 1)

    assert chunked_traits(source, (np.float16, np.float32))["chunks"][0]["data"].dtype == wire


def test_a_fill_below_the_type_is_drawn_as_it_is():
    data = np.full((16,) * 3, -1, np.float32)
    data[2:6, 2:6, 2:6] = 100
    bytes_ = Source(data.shape, (8,) * 3, np.uint8, -1)
    bytes_.set_chunk((0, 0, 0), np.maximum(data[:8, :8, :8], 0))
    pictures = [shot(k3d.volume(v, bounds=BOX, color_map=MAP, color_range=[0, 100], samples=64),
                     screenshot_scale=0.35) for v in (data, bytes_)]

    assert ink(pictures[0]) > 100
    assert abs(ink(pictures[0]) - ink(pictures[1])) < 0.2 * ink(pictures[0])
