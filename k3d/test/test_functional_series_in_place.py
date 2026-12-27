"""A time series gives, at every moment, the picture of the same object built with plain values."""
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import k3d

from .plot_compare import prepare

VERTICES = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], np.float32)
INDICES = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)
PATH = np.random.default_rng(0).random((10, 3)).astype(np.float32) - 0.5
FIELD = np.random.default_rng(1).random((8, 8, 8)).astype(np.float32)
LABELS = np.ones((4, 4, 4), np.uint8)
RED_GREEN = np.array([0, 1, 0, 0, 1, 0, 1, 0], np.float32)
BLUE_YELLOW = np.array([0, 0, 0, 1, 1, 1, 1, 0], np.float32)
RED, BLUE = 0xFF0000, 0x0000FF


def line(shader):
    return lambda **kw: k3d.line(PATH, shader=shader, width=0.05, **kw)


def lines(shader):
    return lambda **kw: k3d.lines(PATH, [[0, 1, 2], [3, 4, 5]], shader=shader, width=0.05, **kw)


def points(shader):
    return lambda **kw: k3d.points(PATH, shader=shader, point_size=0.2, **kw)


def mesh(**kw):
    return k3d.mesh(VERTICES, INDICES, side="double", **kw)


def voxels(**kw):
    return k3d.voxels(LABELS, color_map=[RED], outlines=False, **kw)


def sparse_voxels(**kw):
    return k3d.sparse_voxels([[1, 1, 1, 1]], [3, 3, 3], color_map=[RED], outlines=False, **kw)


def volume_slice(**kw):
    return k3d.volume_slice(FIELD, **{"color_map": RED_GREEN, "color_range": [0, 1], "slice_x": 4, **kw})


SERIES = {
    "line_simple_color": (line("simple"), {"color": {"0": RED, "1": BLUE}}, {"color": BLUE}),
    "line_thick_color": (line("thick"), {"color": {"0": RED, "1": BLUE}}, {"color": BLUE}),
    "lines_simple_color": (lines("simple"), {"color": {"0": RED, "1": BLUE}}, {"color": BLUE}),
    "lines_thick_color": (lines("thick"), {"color": {"0": RED, "1": BLUE}}, {"color": BLUE}),
    "voxels_opacity": (voxels, {"opacity": {"0": 0.2, "1": 0.6}}, {"opacity": 0.6}),
    "sparse_voxels_opacity": (sparse_voxels, {"opacity": {"0": 0.2, "1": 0.6}}, {"opacity": 0.6}),
    "points_3d_color_and_colors": (
        points("3d"),
        {"color": {"0": 0xFFFFFF, "1": 0xFF80FF}, "colors": {"0": [RED] * 10, "1": [0xFFFF00] * 10}},
        {"color": 0xFF80FF, "colors": [0xFFFF00] * 10},
    ),
    "points_mesh_color_and_colors": (
        points("mesh"),
        {"color": {"0": 0xFFFFFF, "1": 0xFF80FF}, "colors": {"0": [RED] * 10, "1": [0xFFFF00] * 10}},
        {"color": 0xFF80FF, "colors": [0xFFFF00] * 10},
    ),
    "mesh_indices_reordered": (
        lambda **kw: k3d.mesh(VERTICES, kw.pop("indices", INDICES), side="double", **kw),
        {"indices": {"0": INDICES, "2": np.array([[2, 3, 0], [2, 0, 1]], np.uint32)}},
        {},
    ),
    "line_radial_segments": (
        line("mesh"), {"radial_segments": {"0": 8, "2": 3}}, {"radial_segments": 6},
    ),
    "points_mesh_detail": (points("mesh"), {"mesh_detail": {"0": 0, "2": 3}}, {"mesh_detail": 2}),
}

# one trait is a series, another one is edited afterwards
EDITS = {
    "volume_slice": (volume_slice, {"slice_x": {"0": 1, "1": 6}}, {"slice_x": 6}, {"slice_z": 3}),
    "mesh": (
        lambda **kw: mesh(attribute=[0, 0.3, 0.6, 1], color_map=RED_GREEN, **kw),
        {"color_range": {"0": [0, 1], "1": [0, 2]}}, {"color_range": [0, 2]},
        {"opacity_function": np.array([0, 0.3, 1, 1], np.float32)},
    ),
    "points": (
        points("3d"), {"colors": {"0": [RED] * 10, "1": [0xFFFF00] * 10}}, {"colors": [0xFFFF00] * 10},
        {"color": 0xFF80FF},
    ),
    "line": (line("simple"), {"color": {"0": RED, "1": BLUE}}, {"color": BLUE}, {"vertices": PATH * 0.5}),
    "marching_cubes": (
        lambda **kw: k3d.marching_cubes(-FIELD, level=-0.6, attribute=FIELD,
                                        **{"color_range": [0, 1], "color_map": RED_GREEN, **kw}),
        {"color_range": {"0": [0, 1], "1": [0, 2]}}, {"color_range": [0, 2]}, {"color_map": BLUE_YELLOW},
    ),
}


@pytest.fixture
def plot():
    prepare()

    before = {name: getattr(pytest.plot, name) for name in ("grid_visible", "time", "time_interpolation")}
    pytest.plot.grid_visible = False
    pytest.plot.camera = [1.6, -2.4, 1.0, 0, 0, 0, 0, 0, 1]

    yield pytest.plot

    while pytest.plot.objects:
        pytest.plot -= pytest.plot.objects[-1]

    for name, value in before.items():
        setattr(pytest.plot, name, value)

    pytest.headless.sync(hold_until_refreshed=True)


def _image():
    pytest.headless.sync(hold_until_refreshed=True)
    image = Image.open(BytesIO(pytest.headless.get_screenshot(True))).convert("RGB")

    return np.asarray(image).astype(np.int16)


def _alone(obj):
    while pytest.plot.objects:
        pytest.plot -= pytest.plot.objects[-1]

    pytest.plot += obj

    return _image()


def _with_series(make, series, constant=()):
    obj = make(**dict(constant))

    # assigned rather than passed, which every factory accepts
    for name, value in series.items():
        setattr(obj, name, value)

    return obj


def _same(got, expected):
    drawn = (np.abs(expected - expected[0, 0]).max(axis=2) > 10).sum()

    assert drawn > 300
    assert (np.abs(got - expected).max(axis=2) > 6).sum() <= drawn * 0.002


@pytest.mark.parametrize("name", list(SERIES))
def test_moment_matches_the_plain_value(plot, name):
    make, series, plain = SERIES[name]

    plot.time = 0.0
    _alone(_with_series(make, series))
    # moved after the object is there, so the change goes through its update()
    plot.time = 1.0
    moment = _image()

    _same(moment, _alone(make(**plain)))


@pytest.mark.parametrize("name", list(EDITS))
def test_edit_beside_a_series(plot, name):
    make, series, plain, edit = EDITS[name]

    plot.time = 0.0
    obj = _with_series(make, series)
    _alone(obj)
    plot.time = 1.0
    _image()

    for key, value in edit.items():
        setattr(obj, key, value)

    edited = _image()
    fresh = make(**plain)

    for key, value in edit.items():
        setattr(fresh, key, value)

    _same(edited, _alone(fresh))


def test_growing_object_is_not_clipped(plot):
    def cloud(scale):
        return k3d.points(PATH, point_size=0.2, color=RED, model_matrix=np.diag([scale] * 3 + [1]))

    obj = cloud(0.1)
    obj.model_matrix = {"0": np.diag([0.1] * 3 + [1]), "1": np.diag([1.0] * 4)}

    plot.time = 0.0
    _alone(obj)
    plot.time = 1.0

    _same(_image(), _alone(cloud(1.0)))


def test_small_scene_seen_from_afar(plot):
    plot.camera = [0, -60, 0, 0, 0, 0, 0, 0, 1]
    image = _alone(mesh(color=RED))

    height, width = image.shape[:2]

    # the middle of the picture, away from the axes in the corner
    assert np.ptp(image[height // 2, width // 2 - 40: width // 2 + 40], axis=0).max() > 50
