"""What Python makes of the values it is given: masks, numpy scalars, turning parents, sizes."""

import warnings

import numpy as np
import pytest

import k3d
from k3d.helpers import check_attribute_color_range, pack_colors
from k3d.transform import Transform

FIELD = np.arange(64, dtype=np.float32).reshape(4, 4, 4)


@pytest.mark.parametrize("factory", [k3d.volume, k3d.mip, k3d.volume_slice])
def test_a_masked_value_is_not_in_the_color_range(factory):
    field = np.ma.masked_greater(FIELD, 50)
    field.data[field.mask] = 1e20

    assert list(factory(field).color_range) == [0.0, 50.0]


def test_the_range_of_a_large_constant_is_not_empty():
    color_range = check_attribute_color_range(np.full(4, 2e7, np.float32))

    assert len(color_range) == 2
    assert np.float32(color_range[0]) < np.float32(color_range[1])


@pytest.mark.parametrize("key", [np.int64, np.float32])
def test_numpy_numbers_are_keys_of_a_time_series(key):
    plot = k3d.plot(camera_animation={key(t): np.array([t, 2, 3, 0, 0, 0, 0, 0, 1.0]) for t in range(2)})
    plot.custom_data = {key(1): np.arange(2)}

    assert plot.get_binary_snapshot()
    assert all(type(t) in (int, float) for t in plot.camera_animation)
    assert plot.trait_metadata("custom_data", "to_json")(plot.custom_data, plot) == {1: [0, 1]}


def test_custom_data_of_an_object_takes_numpy_scalars_and_tuples():
    points = k3d.points([[0, 0, 0]], custom_data={"on": np.bool_(True), "pair": (np.arange(2), np.float32(1))})

    assert points.get_binary()["custom_data"]["on"] is True
    assert len(points.get_binary()["custom_data"]["pair"]) == 2


def test_colors_of_an_object_array_are_what_its_elements_are():
    floats = np.array([[1.0, 0.0, 0.5]], dtype=object)

    assert pack_colors(floats)[0][0] == pack_colors(floats.astype(np.float64))[0][0] == 0xFF0080


def test_a_group_clones_its_members():
    group = k3d.points([[0, 0, 0]], name="a") + k3d.points([[1, 0, 0]], name="b")
    copy = group.clone()

    assert [obj.name for obj in copy] == ["a", "b"]
    assert not {obj.id for obj in copy} & {obj.id for obj in group}


def _turn_z(angle):
    c, s = np.cos(angle), np.sin(angle)

    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])


@pytest.mark.parametrize("angle", [0.3, 2.0, np.pi - 0.01])
@pytest.mark.parametrize("scale", [[1, 1, 1], [2, 0.5, 1], [-1, 1, 1]])
def test_a_child_with_a_key_of_its_own_turns_with_its_parent(angle, scale):
    parent = Transform(custom_matrix={0: np.identity(4), 2: _turn_z(angle)})
    size = np.diag([*scale, 1.0])
    child = Transform(parent=parent, custom_matrix={0: size, 1: size, 2: size})

    assert np.allclose(child.model_matrix[1], _turn_z(angle / 2) @ size, atol=1e-5)


def test_the_box_has_room_for_the_size():
    points = k3d.points([[1, 0, 0]], point_size=4)
    text = k3d.texture_text("a", [1, 0, 0], size=4)

    for obj in (points, text):
        assert np.allclose(obj.get_bounding_box(), [-1, 3, -2, 2, -2, 2])

    points.point_sizes = [2]
    assert np.allclose(points.get_bounding_box(), [0, 2, -1, 1, -1, 1])
    points.shader = "dot"
    assert np.allclose(points.get_bounding_box(), [1, 1, 0, 0, 0, 0])


def test_a_clone_goes_on_choosing_its_colour():
    copy = k3d.points([[0, 0, 0]]).clone()
    copy.colors = [0xFF0000]

    assert copy.color == 0xFFFFFF


def test_snapshots_loaded_one_after_another_keep_their_chunks():
    plot = k3d.plot()
    ids = []

    for corner in (0, 2):
        chunk = k3d.voxel_chunk(np.ones((2, 2, 2), np.uint8), [corner, 0, 0])
        ids.append(chunk.id)
        source = k3d.plot()
        source.voxel_chunks = [chunk]
        _, loaded = plot.load_binary_snapshot(source.get_binary_snapshot())
        assert [c.id for c in loaded] == [chunk.id]

    assert [c.id for c in plot.voxel_chunks] == ids


@pytest.mark.parametrize("make", [
    lambda **kw: k3d.volume(np.zeros((2, 2, 2), np.float32), **kw),
    lambda **kw: k3d.voxels(np.zeros((2, 2, 2), np.uint8), **kw),
], ids=["volume", "voxels"])
def test_bounds_next_to_a_transform_are_named_only_when_given(make):
    place = k3d.transform(translation=[1, 2, 3])

    with pytest.warns(UserWarning, match="ignored: bounds"):
        make(transform=place, bounds=[0, 1, 0, 1, 0, 1])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make(transform=place)
