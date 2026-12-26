"""The automatic color_range: what the data really holds, whichever way the data comes in."""
import warnings

import numpy as np
import pytest

import k3d
from k3d.helpers import check_attribute_color_range, minmax

FIELD = np.arange(512, dtype=np.float32).reshape(8, 8, 8)
VERTICES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
VALUES = np.array([1, 2, 5], np.float32)
FACTORIES = [k3d.volume, k3d.mip, k3d.volume_slice]


class Sparse:
    shape = (8, 8, 8)
    chunks = (8, 8, 8)
    kchunks_initialized = [(0, 0, 0)]

    def get_chunk(self, key):
        return FIELD


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("factory", FACTORIES)
def test_color_range_keyframes_over_chunked_data(factory, count):
    keyframes = {i: [0.0, i + 1.0] for i in range(count)}

    assert factory(Sparse(), color_range=keyframes).color_range == keyframes


@pytest.mark.parametrize("color_range, expected", [
    (None, [0, 511]), ([], [0, 511]), ({}, [0, 511]), ([3, 3], [3, 4]), ({0: [3, 3], 1: []}, {0: [3, 4], 1: [0, 511]}),
])
@pytest.mark.parametrize("factory", FACTORIES)
def test_chunked_and_dense_data_resolve_a_range_alike(factory, color_range, expected):
    assert factory(Sparse(), color_range=color_range).color_range == expected
    assert factory(FIELD, color_range=color_range).color_range == expected


@pytest.mark.parametrize("attribute, expected", [
    ([1, np.inf, 3], [1, 3]),
    ([-np.inf, 1, np.nan, 3], [1, 3]),
    ([np.nan, np.nan], [0, 1]),
    ([np.inf], [0, 1]),
    ([], []),
    ({0: [np.nan] * 2, 1: [1.0, 2.0]}, [1, 2]),
    ({0: [], 1: [1.0, 2.0]}, [1, 2]),
    ({0: [], 1: []}, []),
    ({0: [0.0, np.inf], 1: [1.0, 2.0]}, [0, 2]),
])
def test_only_finite_values_count(attribute, expected):
    data = ({k: np.array(v, np.float32) for k, v in attribute.items()}
            if isinstance(attribute, dict) else np.array(attribute, np.float32))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert list(check_attribute_color_range(data)) == expected


def test_minmax_takes_lists_and_integers():
    assert minmax([7, 0, -2, 13, 1]) == [-2.0, 13.0]
    assert minmax(np.array([[3, 255]], np.uint8)) == [3.0, 255.0]


LIVE = {
    "points": (lambda **kw: k3d.points(VERTICES, **kw), "attribute", VALUES),
    "line": (lambda **kw: k3d.line(VERTICES, **kw), "attribute", VALUES),
    "lines": (lambda **kw: k3d.lines(VERTICES, [[0, 1, 2]], **kw), "attribute", VALUES),
    "mesh": (lambda **kw: k3d.mesh(VERTICES, [[0, 1, 2]], **kw), "attribute", VALUES),
    "mesh_triangles": (lambda **kw: k3d.mesh(VERTICES, [[0, 1, 2]], **kw), "triangles_attribute", [5.0]),
    "mesh_volume": (lambda **kw: k3d.mesh(VERTICES, [[0, 1, 2]], **kw), "volume", FIELD),
    "surface": (lambda **kw: k3d.surface(FIELD[0], **kw), "attribute", FIELD[0]),
    "marching_cubes": (lambda **kw: k3d.marching_cubes(FIELD, level=9, **kw), "attribute", FIELD),
    "texture": (lambda **kw: k3d.texture(**kw), "attribute", FIELD[0]),
    "volume_slice": (lambda **kw: k3d.volume_slice(**{"volume": None, **kw}), "volume", [FIELD, 2 * FIELD]),
}


@pytest.mark.parametrize("name", list(LIVE))
def test_data_set_live_gets_the_range_the_factory_gives(name):
    make, trait, data = LIVE[name]
    fresh, live = make(**{trait: data}), make()
    assert live.color_range == []

    ranges = []
    live.observe(lambda change: ranges.append(live.color_range), trait)
    setattr(live, trait, data)

    assert live.color_range == fresh.color_range and len(fresh.color_range) >= 2
    # already there when the data is announced, so no frame draws one without the other
    assert ranges == [fresh.color_range]


def test_a_range_somebody_chose_is_kept():
    chosen, held = k3d.points(VERTICES, color_range=[0, 9]), k3d.points(VERTICES)
    chosen.attribute = VALUES

    with held.hold_trait_notifications():
        held.attribute = VALUES
        held.color_range = [0, 9]

    assert chosen.color_range == held.color_range == [0, 9]


def test_an_object_built_without_a_colormap_gets_the_default_one():
    obj = k3d.points(VERTICES, color_map=[])
    obj.attribute = {0: VALUES, 1: 2 * VALUES}

    assert obj.color_range == [1, 10]
    np.testing.assert_array_equal(obj.color_map, k3d.points(VERTICES).color_map)
