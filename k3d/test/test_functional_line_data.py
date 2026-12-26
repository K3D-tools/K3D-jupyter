"""What a line is made of: shaders, colours and edges, given at once or edited live."""
import numpy as np
import pytest

import k3d

from .live_edit import differing, image, image_at, ink, shot
from .plot_compare import prepare

POINTS = np.array([[-1, 0, 0], [0, 0.5, 0.4], [1, -0.3, 0.1]], np.float32)
MOVED = POINTS * [1, -1, 0.5]
EDGES = np.array([[0, 1], [1, 2]], np.uint32)
VALUES = np.array([0, 0.5, 1], np.float32)
COLORS = np.array([0xFF0000, 0x00FF00, 0x0000FF], np.uint32)
MAP = k3d.matplotlib_color_maps.Viridis
SHADERS = ["simple", "thick", "mesh"]


def line(vertices=POINTS, **kw):
    return k3d.line(vertices.astype(np.float32), **{"width": 0.05, **kw})


def lines(vertices=POINTS, **kw):
    return k3d.lines(vertices.astype(np.float32), EDGES, indices_type="segment", **{"width": 0.05, **kw})


KINDS = {"line": line, "lines": lines}
MAPPED = {"attribute": VALUES, "color_map": MAP, "color_range": [0.0, 1.0]}

EDITS = {
    "vertices": ({}, {"vertices": MOVED.astype(np.float32)}),
    "color": ({"color": 0xFF0000}, {"color": 0x0000FF}),
    "colors": ({"color": 0xFF0000}, {"colors": COLORS}),
    "attribute": (MAPPED, {"attribute": VALUES[::-1].copy()}),
    "range": (MAPPED, {"color_range": [-1.0, 1.0]}),
    "map": (MAPPED, {"color_map": k3d.matplotlib_color_maps.Reds}),
    "width": ({"color": 0xFF0000}, {"width": 0.1}),
    "colors_to_map": ({"colors": COLORS}, MAPPED),
    "map_to_color": (MAPPED, {"attribute": np.zeros(0, np.float32), "color": 0xFF0000}),
    "shader_and_color": ({"color": 0xFF0000}, {"shader": "other", "color": 0x0000FF}),
}


# lines differ from a line in the order of their buffers alone
@pytest.mark.parametrize("kind, edit", [("line", edit) for edit in EDITS] + [
    ("lines", edit) for edit in ("vertices", "colors", "attribute", "shader_and_color")
])
@pytest.mark.parametrize("shader", SHADERS)
def test_a_live_edit_draws_what_a_fresh_line_does(kind, shader, edit):
    before, after = EDITS[edit]
    after = dict(after)

    if "shader" in after:
        after["shader"] = SHADERS[(SHADERS.index(shader) + 1) % 3]

    given = {"shader": shader, **before, **after}
    vertices = given.pop("vertices", POINTS)
    fresh = shot(KINDS[kind](vertices, **given))
    obj = KINDS[kind](shader=shader, **before)

    shot(obj)

    for name, value in after.items():
        setattr(obj, name, value)

    assert ink(fresh) > 100
    assert differing(image(), fresh) == 0


@pytest.mark.parametrize("shader", SHADERS)
@pytest.mark.parametrize("kind", list(KINDS))
def test_an_attribute_of_the_wrong_length_costs_only_itself(kind, shader):
    other = k3d.points([[0, 0, -0.5]], point_size=0.3, color=0xFF0000)
    plain = shot(other, KINDS[kind](shader=shader, color=0x0000FF))
    wrong = shot(other, KINDS[kind](
        shader=shader, color=0x0000FF, attribute=VALUES[:2], color_map=MAP, color_range=[0.0, 1.0]))

    assert ink(plain) > 500
    assert differing(wrong, plain) == 0


@pytest.mark.parametrize("shader", SHADERS)
def test_nothing_to_draw_leaves_the_others_alone(shader):
    others = [k3d.points([[0, 0, -0.5], [0, 0, 0.5]], point_size=0.3, color=0xFF0000)]
    alone = shot(*others)
    empty = np.zeros((0, 3), np.float32)

    assert ink(alone) > 500

    for obj in (
        k3d.line(empty, shader=shader),
        k3d.line(POINTS[[0, 0]], shader=shader),
        k3d.lines(POINTS, np.zeros((0, 2), np.uint32), indices_type="segment", shader=shader),
    ):
        assert differing(shot(obj, *others), alone) == 0


@pytest.mark.parametrize("repeat", [[0, 0, 1, 2], [0, 1, 1, 2], [0, 1, 2, 2]])
def test_a_repeated_point_does_not_break_a_tube(repeat):
    whole = shot(line(shader="mesh", color=0xFF0000))
    repeated = shot(line(POINTS[repeat], shader="mesh", color=0xFF0000))

    assert ink(whole) > 500
    assert differing(repeated, whole, level=40) < 0.02 * ink(whole)


def test_shader_series_beside_another_series():
    series = line(shader={"0": "simple", "1": "mesh"}, color={"0": 0xFF0000, "1": 0x0000FF})
    shot(series)
    moment = image_at(1.0)
    single = shot(line(shader="mesh", color=0x0000FF))

    assert differing(moment, single) == 0


@pytest.mark.parametrize("fov", [20.0, 60.0, 100.0])
def test_a_thick_line_is_as_wide_as_it_says_at_any_camera_angle(fov):
    prepare()
    plot = pytest.plot
    before = plot.grid_visible, plot.camera_fov, plot.camera_auto_fit
    plot.grid_visible, plot.camera_fov, plot.camera_auto_fit = False, fov, False
    plot.camera = [0, -2.2 / np.tan(np.deg2rad(fov / 2)), 0, 0, 0, 0, 0, 0, 1]
    ends = np.array([[-1, 0, 0], [1, 0, 0]], np.float32)
    strip = np.array([[-1, 0, -0.15], [1, 0, -0.15], [1, 0, 0.15], [-1, 0, 0.15]], np.float32)
    heights = []

    for obj in (
        k3d.mesh(strip, [[0, 1, 2], [0, 2, 3]], side="double", color=0x0000FF),
        k3d.line(ends, width=0.3, color=0x0000FF),
        k3d.vectors(ends[:1], [[2, 0, 0]], use_head=False, line_width=0.3, color=0x0000FF),
    ):
        plot += obj
        picture = image()
        heights.append(int((picture[:, picture.shape[1] // 2, 0] < 200).sum()))
        plot -= obj

    plot.grid_visible, plot.camera_fov, plot.camera_auto_fit = before
    pytest.headless.sync(hold_until_refreshed=True)

    assert heights[0] > 30
    assert max(abs(height - heights[0]) for height in heights) <= 2
