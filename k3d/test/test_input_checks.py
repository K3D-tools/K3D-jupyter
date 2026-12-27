"""Inputs that used to be lost or misread without a word."""
import warnings

import numpy as np
import pytest
from traitlets import TraitError

import k3d
from k3d.helpers import array_to_json, map_colors, to_json
from k3d.transform import Transform

TRIANGLE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
COLOR_MAP = [0, 1, 0, 0, 1, 0, 0, 1]


def test_map_colors_gives_a_nan_the_lowest_colour():
    assert map_colors(np.array([0.0, np.nan, 1.0]), COLOR_MAP, [0, 1]).tolist() == [0xFF0000, 0xFF0000, 0x0000FF]


def test_auto_camera_takes_bounds_as_a_list():
    plot, bounds = k3d.plot(), [-1, 1, -2, 2, -3, 3]

    np.testing.assert_allclose(plot.get_auto_camera(bounds=bounds), plot.get_auto_camera(bounds=np.array(bounds)))


def test_an_extended_float_travels_as_float32():
    assert array_to_json(np.ones(3, np.longdouble))["dtype"] == "float32"


def test_a_misspelled_argument_is_named():
    with pytest.raises(TypeError, match="point_sizee"):
        k3d.points(TRIANGLE, point_sizee=2)


def test_sizes_that_do_not_fit_the_points_are_named():
    with pytest.warns(UserWarning, match="point_sizes") as record:
        k3d.points(TRIANGLE, point_sizes=[1, 2])

    assert record[0].filename == __file__


def test_arguments_a_transform_overrides_are_named():
    with pytest.warns(UserWarning, match="translation"):
        points = k3d.points(TRIANGLE, transform=k3d.transform(scaling=[2, 2, 2]), translation=[1, 0, 0])

    np.testing.assert_allclose(points.model_matrix, np.diag([2, 2, 2, 1]))


def test_ordinary_calls_do_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        k3d.points(TRIANGLE, translation=[1, 0, 0])
        k3d.voxels(np.ones((2, 2, 2), np.uint8), transform=k3d.transform(scaling=[2, 2, 2]))
        k3d.volume(np.ones((2, 2, 2), np.float32), xmin=0, xmax=2)


def test_another_transform_takes_the_object_over():
    first, second = Transform(translation=[1, 0, 0]), Transform(translation=[0, 2, 0])
    points = k3d.points(TRIANGLE, transform=first)

    points.transform = second
    np.testing.assert_allclose(points.model_matrix, second.model_matrix)

    first.translation = [9, 9, 9]
    np.testing.assert_allclose(points.model_matrix, second.model_matrix)

    second.translation = [0, 3, 0]
    np.testing.assert_allclose(points.model_matrix, second.model_matrix)

    points.transform = None
    second.translation = [0, 4, 0]
    assert points.model_matrix[1, 3] == 3


def test_a_clone_owns_its_arrays():
    points = k3d.points({"0": TRIANGLE.copy(), "1": TRIANGLE.copy()}, attribute=np.arange(3, dtype=np.float32))
    copy = points.clone()

    points.positions["0"][0] = 7
    points.attribute[0] = 7

    np.testing.assert_array_equal(copy.positions["0"], TRIANGLE)
    np.testing.assert_array_equal(copy.attribute, [0, 1, 2])


@pytest.mark.parametrize("make", [
    lambda: k3d.points(np.zeros((3, 2), np.float32)),
    lambda: k3d.volume(np.ones((4, 4), np.float32)),
    lambda: k3d.mip(np.ones((4, 4), np.float32)),
    lambda: k3d.volume_slice(np.ones((4, 4), np.float32)),
    lambda: k3d.marching_cubes(np.ones((4, 4), np.float32), 0.5),
    lambda: k3d.plot(camera_fov=0),
    lambda: k3d.plot(screenshot_scale=-1),
], ids=["positions", "volume", "mip", "volume_slice", "marching_cubes", "fov", "scale"])
def test_shapes_and_numbers_nothing_can_draw_are_refused(make):
    with pytest.raises((TraitError, ValueError)):
        make()


MESH = {"attribute": [0, 1, 2], "color_range": [0, 2]}


@pytest.mark.parametrize("make", [
    lambda: k3d.line(TRIANGLE[:, :2]),
    lambda: k3d.lines(np.zeros((3, 4), np.float32), [0, 1, 2]),
    lambda: k3d.mesh(TRIANGLE[:, :2], [0, 1, 2]),
    lambda: k3d.vectors(TRIANGLE[:, :2], TRIANGLE[:, :2]),
    lambda: k3d.mesh(TRIANGLE, [0, 1, 2], color_map=[0, 1, 0, 0], **MESH),
    lambda: k3d.mesh(TRIANGLE, [0, 1, 2], color_map=[0xFF0000, 0xFF], **MESH),
    lambda: k3d.mesh(TRIANGLE, [0, 1, 2], color_map=np.zeros((256, 3)), **MESH),
    lambda: k3d.mesh(TRIANGLE, [0, 1, 2], color_map=[0, 1, 0, 0, np.nan, 0, 0, 1], **MESH),
    lambda: k3d.volume(np.zeros((2, 2, 2), np.float32), opacity_function=[0, 0, 1]),
    lambda: k3d.mesh(TRIANGLE, [0, 1, 2], slice_planes=[1, 0, 0, 0]),
    lambda: k3d.plot(clipping_planes=[[1, 0, 0]]),
])
def test_an_argument_the_page_would_choke_on_is_refused(make):
    with pytest.raises(TraitError):
        make()


def test_the_same_holds_for_a_live_edit():
    mesh, plot = k3d.mesh(TRIANGLE, [0, 1, 2]), k3d.plot()

    for obj, name, value in ((mesh, "model_matrix", np.eye(3)), (mesh, "color_map", {0: COLOR_MAP, 1: [0, 1, 0, 0]}),
                             (mesh, "slice_planes", [1, 0, 0, 0]), (plot, "clipping_planes", [1, 0, 0, 0])):
        before = getattr(obj, name)

        with pytest.raises(TraitError):
            setattr(obj, name, value)

        assert getattr(obj, name) is before


ASCII_STL = b"""solid one
facet normal 0 0 1
outer loop
vertex 0 0 0
vertex 1 0 0
vertex 0 1 0
endloop
endfacet
endsolid one
"""


@pytest.mark.parametrize("wrap", [bytes, bytearray, lambda b: b"\xef\xbb\xbf" + b, lambda b: b.decode()],
                         ids=["bytes", "bytearray", "bom", "str"])
def test_an_ascii_stl_is_read_whichever_way_the_file_was_opened(wrap):
    obj = k3d.stl(wrap(ASCII_STL))

    assert obj.text.lstrip("\ufeff").startswith("solid one")
    assert not obj.binary


def test_a_binary_stl_that_starts_with_solid_stays_binary():
    data = b"solid".ljust(80) + (1).to_bytes(4, "little") + bytes(50)

    assert k3d.stl(data).binary == data


@pytest.mark.parametrize("value", [{"a": [1, 2]}, [1, {"b": 2}], (1, 2)])
def test_to_json_needs_no_owner_for_plain_containers(value):
    assert to_json("name", value) == (value if isinstance(value, dict) else list(value))


def test_a_texture_names_the_format_of_its_image_itself():
    png = b"\x89PNG\r\n\x1a\n" + bytes(16)

    assert k3d.texture(png).file_format == "png"
    assert k3d.texture(png, file_format="jpeg").file_format == "jpeg"
