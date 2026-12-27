"""Data written out as plain lists: read as what it is, or refused with a reason."""

import numpy as np
import pytest
from traitlets import TraitError

import k3d

VOLUME = np.arange(3 * 4 * 5, dtype=np.float32).reshape(3, 4, 5)


def _series(value):
    return {"0": value, "1": value}


def test_a_nested_list_is_one_volume():
    slices = k3d.volume_slice(VOLUME.tolist())

    np.testing.assert_array_equal(slices.volume, VOLUME)
    assert slices.color_range == [0.0, 59.0]

    slices = k3d.volume_slice(VOLUME)
    slices.volume = VOLUME.tolist()
    np.testing.assert_array_equal(slices.volume, VOLUME)

    slices.volume = _series(VOLUME.tolist())
    np.testing.assert_array_equal(slices.volume["1"], VOLUME)


def test_a_list_of_volumes_is_still_channels():
    slices = k3d.volume_slice([VOLUME, VOLUME * 2], color_map=[])

    assert len(slices.volume) == 2
    assert len(k3d.volume_slice([VOLUME.tolist(), VOLUME.tolist()], color_map=[]).volume) == 2


def test_a_series_where_none_is_taken_says_so():
    vectors = k3d.vectors(np.zeros((1, 3), np.float32), np.ones((1, 3), np.float32))

    with pytest.raises(TraitError, match="vectors does not take a time series"):
        vectors.vectors = _series([[1, 2, 3]])
