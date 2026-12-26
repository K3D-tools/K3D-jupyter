"""voxels_group(chunks_ids=...) outside a notebook: the chunks come from plot.voxel_chunks."""
import numpy as np
import pytest

import k3d
from k3d.headless import _SyncState

from .live_edit import differing, image, ink, shot

BOX = [-1, 1, -1, 1, -1, 1]


@pytest.fixture
def chunks():
    block = np.ones((3, 3, 3), np.uint8)

    yield [k3d.voxel_chunk(block, [0, 0, 0]), k3d.voxel_chunk(block * 2, [4, 4, 4])]

    pytest.plot.voxel_chunks = []


def _as_group(chunks):
    return [{"voxels": c.voxels, "coord": c.coord} for c in chunks]


def _expected(chunks):
    return shot(k3d.voxels_group([8] * 3, _as_group(chunks), bounds=BOX), screenshot_scale=0.5)


def _named(chunks, **kwargs):
    return k3d.voxels_group([8] * 3, chunks_ids=[c.id for c in chunks], bounds=BOX, **kwargs)


def test_the_chunks_of_the_plot_are_drawn(chunks):
    expected = _expected(chunks)

    assert ink(expected) > 1000
    assert differing(expected, shot(_named(chunks), screenshot_scale=0.5, voxel_chunks=chunks)) == 0


def test_an_edit_of_a_chunk_and_a_new_one_are_drawn(chunks):
    group = _named(chunks[:1])
    shot(group, screenshot_scale=0.5, voxel_chunks=chunks[:1])

    edited = chunks[0].voxels.copy()
    edited[1:] = 0
    chunks[0].voxels = edited
    pytest.plot.voxel_chunks = chunks
    group.chunks_ids = [c.id for c in chunks]
    live = image()

    assert differing(live, _expected(chunks)) == 0


def test_a_chunk_the_plot_does_not_have_is_left_out(chunks):
    """It used to take the whole group down, the chunks given in full included."""
    both = _named(chunks, voxels_group=_as_group(chunks))

    assert differing(_expected(chunks), shot(both, screenshot_scale=0.5)) == 0


def test_a_chunk_is_sent_once():
    plot = k3d.plot()
    chunk = k3d.voxel_chunk(np.ones((2, 2, 2), np.uint8), [0, 0, 0])
    plot.voxel_chunks = [chunk]
    state = _SyncState(plot)

    assert [c["id"] for c in state.diff()["chunks_diff"]] == [chunk.id]
    assert state.diff()["chunks_diff"] == []

    chunk.voxels = np.zeros((2, 2, 2), np.uint8)

    assert [c["id"] for c in state.diff()["chunks_diff"]] == [chunk.id]
