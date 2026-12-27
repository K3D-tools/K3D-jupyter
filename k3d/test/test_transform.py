import unittest

import numpy as np
import pytest

import k3d

from ..transform import Transform


class TestTransform(unittest.TestCase):
    def test_recompute_translation(self):
        # given
        transform = Transform()
        # when
        transform.translation = [1.0, 2.0, 3.0]
        # then
        self.assertTrue(
            (
                    transform.model_matrix
                    == np.array(
                [
                    [1.0, 0.0, 0.0, 1.0],
                    [0.0, 1.0, 0.0, 2.0],
                    [0.0, 0.0, 1.0, 3.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            ).all()
        )

    def test_recompute_scaling(self):
        # given
        transform = Transform()
        # when
        transform.scaling = [1.0, 2.0, 3.0]
        # then
        self.assertTrue(
            (
                    transform.model_matrix
                    == np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 2.0, 0.0, 0.0],
                    [0.0, 0.0, 3.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            ).all()
        )

    def test_drawable_notification(self):
        # given
        transform = Transform()
        points = k3d.points([0, 0, 1])
        transform.add_drawable(points)
        # when
        transform.scaling = [1.0, 2.0, 3.0]
        # then
        self.assertTrue(
            (
                    points.model_matrix
                    == np.array(
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 2.0, 0.0, 0.0],
                    [0.0, 0.0, 3.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            )
            ).all()
        )


def test_a_new_parent_takes_over():
    a, b = Transform(translation=[1, 0, 0]), Transform(translation=[5, 0, 0])
    child = Transform(parent=a)
    points = k3d.points([0, 0, 1])
    child.add_drawable(points)

    child.parent = b
    assert points.model_matrix[0, 3] == 5
    b.translation = [6, 0, 0]
    assert points.model_matrix[0, 3] == 6
    a.translation = [9, 0, 0]
    assert points.model_matrix[0, 3] == 6 and a.children == []

    child.parent = None
    np.testing.assert_array_equal(points.model_matrix, np.eye(4))
    b.translation = [7, 0, 0]
    np.testing.assert_array_equal(points.model_matrix, np.eye(4))


def test_a_transform_cannot_be_its_own_ancestor():
    a = Transform()
    b = Transform(parent=a)

    with pytest.raises(ValueError, match="ancestor"):
        a.parent = b
    assert a.parent is None


SERIES = {"0": np.eye(4), "1": np.diag([2, 2, 2, 1.0])}


@pytest.mark.parametrize("make", [
    lambda **kw: k3d.points([0, 0, 1], **kw),
    lambda **kw: k3d.mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]], **kw),
    lambda **kw: k3d.voxels(np.ones((2, 2, 2), np.uint8), **kw),
    lambda **kw: k3d.text("a", **kw),
    k3d.light,
], ids=["points", "mesh", "voxels", "text", "light"])
def test_factories_take_a_model_matrix_series(make):
    series = make(model_matrix=SERIES, translation=[1, 2, 3]).model_matrix

    assert list(series) == ["0", "1"]
    for key, matrix in SERIES.items():
        np.testing.assert_allclose(series[key], make(model_matrix=matrix, translation=[1, 2, 3]).model_matrix)


def test_a_series_reaches_the_children():
    parent = Transform(custom_matrix=SERIES)
    child = Transform(translation=[1, 0, 0], parent=parent)
    assert [m[0, 3] for m in child.model_matrix.values()] == [1, 2]

    # a second series brings its own moments, the parent is blended at them
    child.custom_matrix = {0.5: np.eye(4), 1.0: np.eye(4)}
    assert {float(t): m[0, 3] for t, m in child.model_matrix.items()} == {0.0: 1.0, 0.5: 1.5, 1.0: 2.0}

    parent.custom_matrix = np.eye(4)
    child.custom_matrix = np.eye(4)
    assert child.model_matrix.shape == (4, 4)


if __name__ == "__main__":
    unittest.main()


def test_growing_out_of_nothing_does_not_turn():
    from ..transform import _between

    turned = np.array([[0, -2, 0, 1], [2, 0, 0, 0], [0, 0, 2, 0], [0, 0, 0, 1]], np.float64)
    nothing = np.diag([0.0, 0.0, 0.0, 1.0])

    np.testing.assert_allclose(_between(nothing, turned, 0.25), nothing * 0.75 + turned * 0.25, atol=1e-12)
    np.testing.assert_allclose(_between(turned, nothing, 0.25), nothing * 0.25 + turned * 0.75, atol=1e-12)
