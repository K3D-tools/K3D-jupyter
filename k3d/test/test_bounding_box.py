"""Bounding boxes on the Python side feed camera_auto_fit and get_auto_grid, so a wrong one is a
wrong first view, and one that raises takes get_auto_camera down with it.

None of this touches a browser: the boxes are computed from the traits alone.
"""

import warnings

import numpy as np
import pytest

import k3d


def test_vectors_box_spans_origin_to_tip():
    """The components of a vector are not positions; the tip is origin plus vector."""
    v = k3d.vectors([[10, 10, 10]], [[1, 0, 0]])

    assert np.allclose(v.get_bounding_box(), [10, 11, 10, 10, 10, 10])


@pytest.mark.parametrize("vectors, expected", [
    (
        np.array([[[[0, 0, 0], [0, 0, 0]], [[0, 0, 0], [0, 0, 0]]],
                  [[[0, 0, 0], [0, 0, 0]], [[0, 0, 0], [8, -4, 2]]]], dtype=np.float32),
        [-0.5, 4, -2, 0, -0.5, 1],
    ),
    (
        np.array([[[0, 0], [0, 0]], [[0, 0], [-8, 6]]], dtype=np.float32),
        [-4, 0, -0.5, 3, 0, 0],
    ),
])
def test_vector_field_box_spans_grid_origins_and_arrow_tips(vectors, expected):
    field = k3d.vector_field(vectors, scale=2)
    plot = k3d.plot()
    plot += field

    assert np.allclose(field.get_bounding_box(), expected)
    assert np.allclose(plot.get_auto_grid(), expected)
    expected_center = (np.array(expected[::2]) + np.array(expected[1::2])) / 2
    assert np.allclose(plot.get_auto_camera()[3:6], expected_center)


def test_voxels_honours_separate_bound_arguments():
    """voxels() used to always inject its own "bounds" into kwargs, even when the caller
    passed xmin/xmax/... instead of bounds. process_transform_arguments only falls back to
    those separate arguments when "bounds" is absent from kwargs, so they were silently
    dropped and the object was placed at the data-derived default box instead.
    """
    data = np.ones((4, 4, 4), np.uint8)

    v = k3d.voxels(data, xmin=-1, xmax=1, ymin=-1, ymax=1, zmin=-1, zmax=1)

    assert np.allclose(v.get_bounding_box(), [-1, 1, -1, 1, -1, 1])


def test_voxels_without_bounds_keeps_data_derived_box():
    """With no bounds and no separate arguments, the box still comes from the data shape."""
    data = np.ones((4, 5, 6), np.uint8)

    v = k3d.voxels(data)

    assert np.allclose(v.get_bounding_box(), [0, 6, 0, 5, 0, 4])


def test_auto_grid_is_min_max_interleaved():
    p = k3d.plot()
    p += k3d.points(np.array([[0, 0, 0], [2, 4, 6]], dtype=np.float32), point_size=0.5)

    # with the points whole, as the grid in the browser has them
    assert np.allclose(p.get_auto_grid(), [-0.25, 2.25, -0.25, 4.25, -0.25, 6.25])


def test_auto_grid_skips_2d_text_and_spans_every_frame():
    p = k3d.plot()
    p += k3d.points(np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float32))
    p += k3d.text2d("title")
    p += k3d.text("far", position=[5, 0, 0])
    p += k3d.points({
        "0.0": np.array([[0, 0, 0]], dtype=np.float32),
        "1.0": np.array([[0, 0, 9]], dtype=np.float32),
    })

    grid = p.get_auto_grid()

    assert grid.shape == (6,)
    assert np.allclose(grid, [-0.5, 5, -0.5, 1.5, -0.5, 9.5])


def test_auto_camera_survives_a_2d_overlay():
    p = k3d.plot()
    p += k3d.text2d("only an overlay")
    p += k3d.points(np.array([[0, 0, 0], [1, 1, 1]], dtype=np.float32))

    camera = p.get_auto_camera()

    assert len(camera) == 9
    assert np.all(np.isfinite(camera))


@pytest.mark.parametrize("empty", [
    lambda: k3d.points([]),
    lambda: k3d.points(np.full((2, 3), np.nan, np.float32)),
    lambda: k3d.line([]),
    lambda: k3d.mesh([], []),
    lambda: k3d.vectors([], []),
], ids=["points", "nan_points", "line", "mesh", "vectors"])
def test_an_object_without_points_has_no_box(empty):
    p = k3d.plot()
    p += k3d.points([[10, 10, 10], [11, 11, 11.0]])
    p += empty()

    assert np.allclose(p.get_auto_grid(), [9.5, 11.5] * 3)


def test_a_point_that_is_not_finite_is_left_out_of_the_box():
    points = k3d.points([[0, 0, 0], [1, 2, 3], [np.inf, 0, 0], [9, np.nan, 9]])

    assert np.allclose(points.get_bounding_box(), [-0.5, 1.5, -0.5, 2.5, -0.5, 3.5])


LABEL_FACTORIES = [k3d.text, k3d.label, k3d.texture_text]


@pytest.mark.parametrize("factory", LABEL_FACTORIES)
@pytest.mark.parametrize("bad", [
    [9, np.nan, 9], [np.inf, 9, 9], [9, -np.inf, 9], [np.nan, np.nan, np.nan],
])
def test_nonfinite_label_positions_do_not_expand_bounds(factory, bad):
    """A position is valid only when all three coordinates are finite."""
    good = factory("known", position=[1, 2, 3])
    mixed = factory(["known", "missing"], position=np.asarray([[1, 2, 3], bad], np.float32))

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        np.testing.assert_array_equal(mixed.get_bounding_box(), good.get_bounding_box())


@pytest.mark.parametrize("factory", LABEL_FACTORIES)
@pytest.mark.parametrize("bad", [[np.nan, np.nan, np.nan], [np.inf, 1, 1]])
def test_all_nonfinite_label_positions_do_not_break_auto_camera(factory, bad):
    p = k3d.plot()
    empty_grid = p.get_auto_grid().copy()
    obj = factory("missing", position=np.asarray(bad, np.float32))

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        assert obj.get_bounding_box() is None
        p += obj
        np.testing.assert_array_equal(p.get_auto_grid(), empty_grid)
        assert np.isfinite(p.get_auto_camera()).all()
        p += k3d.points([[10, 10, 10], [11, 11, 11]])
        np.testing.assert_allclose(p.get_auto_grid(), [9.5, 11.5] * 3)
        assert np.isfinite(p.get_auto_camera()).all()


@pytest.mark.parametrize("factory", LABEL_FACTORIES)
def test_nonfinite_keyframes_preserve_bounds(factory):
    good = factory("known", position=[1, 2, 3])
    mixed = factory("label", position={
        "0.0": np.array([1, 2, 3], np.float32),
        "1.0": np.array([99, np.nan, 99], np.float32),
    })

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        np.testing.assert_array_equal(mixed.get_bounding_box(), good.get_bounding_box())


@pytest.mark.parametrize("factory", LABEL_FACTORIES)
def test_valid_positions_and_transform_are_unchanged(factory):
    good = factory("known", position=[1, 2, 3])
    moved = factory("known", position=[1, 2, 3], translation=[3, 4, 5])

    np.testing.assert_allclose(
        moved.get_bounding_box(), good.get_bounding_box() + np.array([3, 3, 4, 4, 5, 5])
    )
