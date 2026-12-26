import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from ipywidgets.widgets.widget import _remove_buffers

import k3d
from k3d.chunked import chunked_bounds, chunked_traits, is_chunked

REPO = Path(__file__).resolve().parents[2]


class Source:
    """The chunk protocol and nothing else, laid out as chunky3d's Sparse lays it out."""

    def __init__(self, shape, chunks=(4, 4, 4), dtype=np.float32, fill_value=0, origin=None, spacing=None):
        self.shape = shape
        self.chunks = chunks
        self.dtype = dtype
        self.fill_value = fill_value
        self._grid = {}

        if origin is not None:
            self.origin = origin
            self.spacing = spacing

    @property
    def kchunks_initialized(self):
        return set(self._grid.keys())

    def get_chunk(self, key):
        return self._grid[key].copy()

    def set_chunk(self, key, value):
        self._grid[key] = np.broadcast_to(np.asarray(value, self.dtype), self.chunks).copy()


def sphere(dtype=np.float32):
    source = Source((10, 12, 14), dtype=dtype, origin=(1.0, 2.0, 3.0), spacing=(0.5, 0.25, 2.0))
    z, y, x = np.mgrid[0:12, 0:12, 0:16].astype(np.float32)
    field = 5.0 - np.sqrt((x - 6) ** 2 + (y - 6) ** 2 + (z - 5) ** 2)

    for key in np.ndindex(3, 3, 4):
        block = field[key[0] * 4:key[0] * 4 + 4, key[1] * 4:key[1] * 4 + 4, key[2] * 4:key[2] * 4 + 4]

        if (block > 0).any():
            source.set_chunk(key, np.maximum(block, 0))

    return source


def test_a_dense_array_is_not_a_chunk_source():
    assert not is_chunked(np.zeros((4, 4, 4)))
    assert is_chunked(sphere())


def test_chunks_carry_their_first_voxel_in_xyz():
    source = Source((8, 8, 12))
    source.set_chunk((1, 0, 2), 3)

    traits = chunked_traits(source)

    assert traits["space_size"].tolist() == [12, 8, 8]
    assert [c["coord"].tolist() for c in traits["chunks"]] == [[8, 0, 4]]
    assert traits["chunks"][0]["data"].shape == (4, 4, 4)


def test_a_chunk_that_only_repeats_the_fill_value_stays_home():
    source = Source((8, 8, 8), fill_value=7)
    source.set_chunk((0, 0, 0), 7)
    source.set_chunk((0, 1, 0), 1)

    assert [c["coord"].tolist() for c in chunked_traits(source)["chunks"]] == [[0, 4, 0]]


@pytest.mark.parametrize("fill, kept", [(7, 1), (np.nan, 0)])
def test_a_chunk_of_holes_travels_when_the_space_around_it_is_a_value(fill, kept):
    source = Source((8, 8, 8), fill_value=fill)
    source.set_chunk((1, 1, 1), np.nan)

    # with nothing to send, a chunk of the fill value stands at the origin
    assert sum(c["coord"].any() for c in chunked_traits(source)["chunks"]) == kept


@pytest.mark.parametrize("dtype, wire", [
    (np.uint8, np.uint8), (np.bool_, np.uint8), (np.int16, np.int16), (np.float32, np.float32),
    (np.float64, np.float32), (np.float16, np.float32), (np.int64, np.float32), (np.uint16, np.float32),
])
def test_a_chunk_travels_in_a_dtype_the_browser_reads(dtype, wire):
    source = Source((4, 4, 4), dtype=dtype)
    source.set_chunk((0, 0, 0), 1)

    assert chunked_traits(source)["chunks"][0]["data"].dtype == wire


def test_float16_stays_for_an_object_that_reads_it():
    source = Source((4, 4, 4), dtype=np.float16)
    source.set_chunk((0, 0, 0), 1)

    assert chunked_traits(source, (np.float16, np.float32))["chunks"][0]["data"].dtype == np.float16


def test_a_fill_value_that_is_no_number_becomes_zero():
    assert chunked_traits(Source((4, 4, 4), fill_value=np.nan))["fill_value"] == 0.0


def test_a_chunk_of_another_size_is_refused():
    source = Source((8, 8, 8))
    source._grid[(0, 0, 0)] = np.ones((4, 4, 2), np.float32)

    with pytest.raises(ValueError, match="chunk"):
        chunked_traits(source)


def test_bounds_span_voxel_centres_or_whole_voxels():
    source = sphere()

    assert chunked_bounds(source) == [1.0, 7.5, 2.0, 4.75, 3.0, 21.0]
    assert chunked_bounds(source, cell_centred=True) == [0.75, 7.75, 1.875, 4.875, 2.0, 22.0]
    assert chunked_bounds(Source((4, 4, 4))) is None


def test_marching_cubes_takes_a_chunk_source():
    obj = k3d.marching_cubes(sphere(), level=0.5)

    assert obj.scalar_field.size == 0
    assert obj.space_size.tolist() == [14, 12, 10]
    assert 0 < len(obj.chunks) < 36
    np.testing.assert_allclose(obj.get_bounding_box(), [1.0, 7.5, 2.0, 4.75, 3.0, 21.0])


def test_bounds_given_by_the_caller_win_over_the_origin():
    obj = k3d.marching_cubes(sphere(), level=0.5, bounds=[0, 1, 0, 1, 0, 1])

    np.testing.assert_allclose(obj.get_bounding_box(), [0, 1, 0, 1, 0, 1])


def test_a_chunked_marching_cubes_takes_no_attribute():
    with pytest.raises(ValueError, match="attribute"):
        k3d.marching_cubes(sphere(), level=0.5, attribute=np.zeros((2, 2, 2)))


def test_a_dense_marching_cubes_is_untouched():
    obj = k3d.marching_cubes(np.zeros((4, 4, 4), np.float32), level=0.5)

    assert obj.chunks == []
    assert obj.space_size.size == 0
    assert obj.scalar_field.shape == (4, 4, 4)


def test_chunks_leave_as_buffers():
    obj = k3d.marching_cubes(sphere(np.uint8), level=0.5)

    state, paths, buffers = _remove_buffers(obj.get_state(["chunks", "space_size", "fill_value"]))

    json.dumps(state, allow_nan=False)
    assert ["chunks", 0, "data", "data"] in paths
    assert state["chunks"][0]["data"]["dtype"] == "uint8"
    assert list(state["chunks"][0]["data"]["shape"]) == [4, 4, 4]


def test_chunks_survive_a_snapshot():
    source = k3d.plot()
    source += k3d.marching_cubes(sphere(), level=0.5)
    restored = k3d.plot()

    restored.load_binary_snapshot(source.get_binary_snapshot(1))

    before, after = source.objects[0], restored.objects[0]
    assert len(after.chunks) == len(before.chunks)
    assert after.space_size.tolist() == before.space_size.tolist()
    np.testing.assert_array_equal(after.chunks[0]["data"], before.chunks[0]["data"])
    np.testing.assert_array_equal(after.chunks[0]["coord"], before.chunks[0]["coord"])


def test_volume_slice_takes_a_chunk_source():
    obj = k3d.volume_slice(sphere(), slice_z=5)

    # an empty array, not a list: the colour legend reads a list as one volume per channel
    assert isinstance(obj.volume, np.ndarray) and obj.volume.size == 0
    assert obj.space_size.tolist() == [14, 12, 10]
    assert 0 < len(obj.chunks) < 36
    # the box the voxels fill: half a voxel past the first and the last centre
    np.testing.assert_allclose(obj.get_bounding_box(), [0.75, 7.75, 1.875, 4.875, 2.0, 22.0])


def test_the_colour_range_of_a_chunked_volume_is_read_off_its_chunks():
    source = Source((8, 8, 8), fill_value=-1)
    source.set_chunk((0, 0, 0), 3)
    source._grid[(1, 1, 1)] = np.full((4, 4, 4), np.nan, np.float32)
    source._grid[(1, 1, 1)][0, 0, 0] = 7

    assert k3d.volume_slice(source).color_range == [-1.0, 7.0]
    assert k3d.volume_slice(source, color_range=[0, 2]).color_range == [0.0, 2.0]


def test_a_chunked_volume_keeps_float16_and_bytes():
    for dtype in (np.float16, np.uint8):
        source = Source((4, 4, 4), dtype=dtype)
        source.set_chunk((0, 0, 0), 1)

        assert k3d.volume_slice(source).chunks[0]["data"].dtype == dtype


def test_mip_takes_a_chunk_source():
    obj = k3d.mip(sphere())

    assert obj.volume.size == 0
    assert obj.space_size.tolist() == [14, 12, 10]
    assert 0 < len(obj.chunks) < 36
    assert obj.color_range == [0.0, pytest.approx(5.0)]
    np.testing.assert_allclose(obj.get_bounding_box(), [0.75, 7.75, 1.875, 4.875, 2.0, 22.0])


def test_volume_takes_a_chunk_source():
    obj = k3d.volume(sphere())

    assert obj.volume.size == 0
    assert obj.space_size.tolist() == [14, 12, 10]
    assert 0 < len(obj.chunks) < 36
    assert obj.color_range == [0.0, pytest.approx(5.0)]
    np.testing.assert_allclose(obj.get_bounding_box(), [0.75, 7.75, 1.875, 4.875, 2.0, 22.0])


def test_a_dense_volume_is_untouched():
    obj = k3d.volume(np.arange(64, dtype=np.float32).reshape(4, 4, 4))

    assert obj.chunks == []
    assert obj.color_range == [0.0, 63.0]


def test_a_dense_mip_is_untouched():
    obj = k3d.mip(np.arange(64, dtype=np.float32).reshape(4, 4, 4))

    assert obj.chunks == []
    assert obj.color_range == [0.0, 63.0]


def test_a_dense_volume_slice_is_untouched():
    obj = k3d.volume_slice(np.zeros((4, 4, 4), np.float32))

    assert obj.chunks == []
    assert obj.space_size.size == 0
    assert obj.volume.shape == (4, 4, 4)


@pytest.mark.parametrize("script, least", [("marching_cubes_chunked.js", 6), ("sparse_atlas.js", 10)])
def test_the_chunked_field_reads_as_the_dense_one(script, least):
    # the browser side, run in node: triangles of the chunked walk, samples of the brick atlas
    node = shutil.which("node")

    if node is None or not (REPO / "js" / "src").exists():
        pytest.skip("needs node and the js sources")

    script = Path(__file__).parent / "fixtures" / script
    result = subprocess.run([node, str(script), str(REPO / "js")], capture_output=True, text=True, timeout=120)

    assert result.returncode == 0, result.stdout + result.stderr
    assert "FAIL" not in result.stdout and result.stdout.count("OK") >= least
