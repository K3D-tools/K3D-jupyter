"""Keyframe introspection and frame stepping, kernel side, without a browser."""

import numpy as np
import pytest

import k3d
from k3d.helpers import map_colors

A = np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float32)


def _plot():
    plot = k3d.plot()
    plot += k3d.points({"0.0": A, "0.5": A * 2, "2.0": A * 3})

    return plot


def test_times_are_the_union_over_objects():
    plot = _plot()
    plot += k3d.points({"1.0": A})

    assert plot.get_time_series_times() == [0.0, 0.5, 1.0, 2.0]


def test_times_ignore_plain_dict_traits():
    plot = k3d.plot()
    plot += k3d.points(A, custom_data={"7.0": 1})

    assert plot.get_time_series_times() == []


def test_times_include_camera_animation():
    plot = k3d.plot()
    plot.camera_animation = {"3.0": [1, 2, 3, 0, 0, 0, 0, 0, 1]}

    assert plot.get_time_series_times() == [3.0]


def test_range_always_contains_zero():
    plot = k3d.plot()
    plot += k3d.points({"4.0": A, "6.0": A * 2})

    assert plot.get_time_series_range() == [0.0, 6.0]


def test_range_of_an_empty_plot():
    assert k3d.plot().get_time_series_range() == [0.0, 0.0]


def test_stepping_starts_from_the_nearest_keyframe():
    plot = _plot()
    plot.time = 0.6

    assert plot.next_frame() == 2.0
    assert plot.previous_frame() == 0.5
    assert plot.previous_frame() == 0.0


def test_stepping_clamps_at_both_ends():
    plot = _plot()

    assert plot.previous_frame() == 0.0

    plot.time = 2.0

    assert plot.next_frame() == 2.0


def test_stepping_without_a_time_series_is_a_noop():
    plot = k3d.plot()
    plot += k3d.points(A)
    plot.time = 0.25

    assert plot.next_frame() == 0.25
    assert plot.time == 0.25


@pytest.mark.parametrize("step", [2, -2])
def test_stepping_by_more_than_one(step):
    plot = _plot()
    plot.time = 0.5

    expected = 2.0 if step > 0 else 0.0

    assert plot.step_frame(step) == expected


TRIANGLE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
FIELD = np.linspace(0, 100, 8, dtype=np.float32).reshape(2, 2, 2)
VALUES = np.array([0, 50, 100], dtype=np.float32)

FACTORIES = {
    "points": lambda **kw: k3d.points(TRIANGLE, attribute=VALUES, **kw),
    "line": lambda **kw: k3d.line(TRIANGLE, attribute=VALUES, **kw),
    "lines": lambda **kw: k3d.lines(TRIANGLE, [[0, 1, 2]], attribute=VALUES, **kw),
    "mesh": lambda **kw: k3d.mesh(TRIANGLE, [[0, 1, 2]], attribute=VALUES, **kw),
    "mesh_triangles": lambda **kw: k3d.mesh(TRIANGLE, [[0, 1, 2]], triangles_attribute=[100], **kw),
    "mesh_volume": lambda **kw: k3d.mesh(
        TRIANGLE, [[0, 1, 2]], volume=FIELD, volume_bounds=[0, 1, 0, 1, 0, 1], **kw
    ),
    "surface": lambda **kw: k3d.surface(FIELD[0], attribute=FIELD[1], **kw),
    "marching_cubes": lambda **kw: k3d.marching_cubes(FIELD, level=50, attribute=FIELD, **kw),
    "volume_slice": lambda **kw: k3d.volume_slice(FIELD, **kw),
}


@pytest.mark.parametrize("count", [2, 3])
@pytest.mark.parametrize("factory", list(FACTORIES))
def test_color_range_keyframes_survive_the_factory(factory, count):
    keyframes = {str(i): [0.0, i + 1.0] for i in range(count)}

    obj = FACTORIES[factory](color_range=keyframes)

    assert obj.color_range == keyframes


def test_volume_slice_resolves_each_color_range_keyframe_per_channel():
    obj = k3d.volume_slice([FIELD, 2 * FIELD], color_range={"0": [5, 5], "1": [0, 2]})

    assert obj.color_range == {"0": [5, 6, 5, 6], "1": [0, 2, 0, 2]}


def test_empty_color_range_dict_means_the_data_range():
    obj = k3d.points(TRIANGLE, attribute=VALUES, color_range={})

    assert obj.color_range == [0, 100]
    assert np.array_equal(
        map_colors(VALUES, k3d.basic_color_maps.Jet, {}),
        map_colors(VALUES, k3d.basic_color_maps.Jet),
    )


def test_map_colors_rejects_a_color_range_time_series():
    with pytest.raises(ValueError, match="time series"):
        map_colors(VALUES, k3d.basic_color_maps.Jet, {"0": [0, 1], "1": [0, 2]})
