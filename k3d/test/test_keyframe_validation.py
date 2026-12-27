"""A keyframe of a time series is held to everything the same value given on its own is."""
import json
import warnings

import numpy as np
import pytest
from traitlets import TraitError, validate

import k3d
from k3d.objects import Mesh, Points

FIELD = np.arange(64).reshape(4, 4, 4)
VERTICES = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
BOX = [0, 1, 0, 1, 0, 1]

VOLUMES = {
    "volume": k3d.volume,
    "mip": k3d.mip,
    "volume_slice": k3d.volume_slice,
    "mesh": lambda volume: k3d.mesh(VERTICES, [[0, 1, 2]], volume=volume, volume_bounds=BOX),
}


@pytest.fixture(autouse=True)
def quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


@pytest.mark.parametrize("dtype", ["u1", "i1", "u2", "i2", "i4", "f8", "f2", "f4"])
@pytest.mark.parametrize("name", list(VOLUMES))
def test_volume_keyframes_get_the_dtype_of_a_plain_volume(name, dtype):
    data = FIELD.astype(dtype)
    plain, series = VOLUMES[name](data), VOLUMES[name]({"0": data, "1": data})

    for frame in series.volume.values():
        assert frame.dtype == plain.volume.dtype
        np.testing.assert_array_equal(frame, plain.volume)
    assert series.color_range == plain.color_range

    plain.volume = {0: data}
    assert plain.volume[0].dtype == series.volume["0"].dtype


def test_rgb_volume_keyframes_stay_measured_colour():
    rgb = np.zeros((2, 2, 2, 3), np.uint8)
    series, plain = k3d.volume({0: rgb, 1: rgb}), k3d.volume(rgb)

    assert series.volume[1].dtype == np.uint8
    assert series.color_range == plain.color_range == []
    assert np.size(series.color_map) == np.size(plain.color_map) == 0


def test_each_multichannel_keyframe_is_checked():
    series = k3d.volume_slice({0: [FIELD.astype("u1")] * 2, 1: [2 * FIELD.astype("u1")] * 2})

    assert [channel.dtype for channel in series.volume[1]] == [np.float32] * 2
    assert series.color_range == [0.0, 126.0, 0.0, 126.0]

    with pytest.raises(TraitError, match="one or two channels"):
        series.volume = {0: [FIELD.astype("f4")] * 3}


def test_class_validators_run_on_every_keyframe():
    with pytest.raises(TraitError):
        k3d.volume(FIELD.astype("f4"), samples={0: 10.0, 1: -1.0})
    with pytest.raises(TraitError, match="wrong size"):
        k3d.points(VERTICES, colors={0: [1, 2, 3], 1: [1, 2]})

    points = k3d.points(VERTICES, colors={0: [1, 2, 3], 1: []})
    assert points.colors[0].dtype == np.uint32

    with points.hold_trait_notifications():
        points.positions = np.zeros((2, 3), np.float32)
        points.colors = {0: [1, 2]}
    assert points.colors[0].tolist() == [1, 2]


def test_a_subclass_validator_sees_single_values():
    seen = []

    class Watched(Points):
        @validate("opacity")
        def _watch(self, proposal):
            seen.append(proposal["value"])
            return proposal["value"]

    obj = Watched(positions=VERTICES)
    seen.clear()
    obj.opacity = {0: 0.25, 1: 0.5}

    assert seen == [0.25, 0.5]


@pytest.mark.parametrize("bad", [{}, {"a": 0.5}, {0: 2.0}], ids=["empty", "key", "value"])
def test_a_malformed_series_is_refused(bad):
    with pytest.raises(TraitError):
        k3d.mesh(VERTICES, [[0, 1, 2]], opacity=bad)

    obj = k3d.mesh(VERTICES, [[0, 1, 2]])
    with pytest.raises(TraitError):
        obj.opacity = bad
    assert obj.opacity == 1.0


def test_a_malformed_volume_series_is_not_kept_as_an_object_array():
    with pytest.raises(TraitError):
        k3d.volume({0: "abc"}, color_range=[0, 1])


def test_no_keyframes_is_no_data_for_arrays_and_lists():
    assert k3d.points(VERTICES, colors={}).colors.size == 0
    assert k3d.points(VERTICES, color_range={}).color_range == []

    plot = k3d.plot()
    plot.camera_animation = {}
    assert plot.camera_animation == []


PLANES = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.5]]


@pytest.mark.parametrize("planes", [
    np.array(PLANES), np.array(PLANES, np.float32), [np.array(p) for p in PLANES], tuple(PLANES)
], ids=["array", "float32", "list_of_arrays", "tuple"])
def test_planes_given_as_arrays_are_plain_lists_on_the_wire(planes):
    obj = k3d.mesh(VERTICES, [[0, 1, 2]], slice_planes=planes)
    assert json.loads(json.dumps(obj.slice_planes)) == PLANES

    obj.slice_planes = {0: planes, 1: planes}
    assert json.loads(json.dumps(obj.slice_planes)) == {"0": PLANES, "1": PLANES}

    plot = k3d.plot()
    plot.clipping_planes = planes
    assert json.loads(json.dumps(plot.clipping_planes)) == PLANES


def test_color_range_given_as_an_array_is_plain_numbers():
    obj = Mesh(vertices=VERTICES, indices=[[0, 1, 2]], color_range={0: np.array([0, 1], np.float32)})

    assert json.dumps(obj.color_range) == '{"0": [0.0, 1.0]}'


def test_series_survive_a_binary_round_trip():
    plot, restored = k3d.plot(), k3d.plot()
    plot += k3d.volume({"0": FIELD.astype("u1"), "1": FIELD.astype("i2")}, color_range={"0": [0, 1], "1": [0, 2]})
    restored.load_binary_snapshot(plot.get_binary_snapshot())

    for key, frame in plot.objects[0].volume.items():
        np.testing.assert_array_equal(restored.objects[0].volume[key], frame)
    assert restored.objects[0].color_range == {"0": [0.0, 1.0], "1": [0.0, 2.0]}
