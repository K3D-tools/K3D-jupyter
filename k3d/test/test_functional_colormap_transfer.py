"""What a value turns into: colour stops, opacity stops, no data, hidden voxels."""
import numpy as np
import pytest

import k3d
from k3d.colormaps import basic_color_maps, paraview_color_maps

from .field_probe import TOP, differing, drawn, pixel, render
from .plot_compare import prepare

BLACK = [0, 0, 0, 0, 1, 0, 0, 0]
GREY = [0, 0, 0, 0, 1, 1, 1, 1]
WHITE = [255, 255, 255]


def _cells(values, make=k3d.texture, **kwargs):
    """The colours of a row of values, drawn flat."""
    row = np.asarray(values, np.float32)[None]
    data = {"attribute": row} if make is k3d.texture else {"volume": row[None]}
    given = {"color_range": [0, 1], "interpolation": False}
    image = render(make(**{**data, **given, **kwargs}), camera=TOP, lighting=0)

    return np.array([pixel(image, (i + 0.5) / len(values) - 0.5, 0.01) for i in range(len(values))])


def test_two_stops_at_one_position_are_a_step():
    step = [0, 1, 0, 0, 0.5, 1, 0, 0, 0.5, 0, 0, 1, 1, 0, 0, 1]

    assert _cells([0.1, 0.45, 0.55, 0.8], color_map=step).tolist() == [[255, 0, 0]] * 2 + [[0, 0, 255]] * 2


def test_two_opacity_stops_at_one_position_are_a_step():
    cells = _cells([0.1, 0.45, 0.55, 0.8], color_map=BLACK, opacity_function=[0, 0, 0.5, 0, 0.5, 1, 1, 1])

    assert cells[:, 0].tolist() == [255, 255, 0, 0]


@pytest.mark.parametrize("name, color_map", [
    ("0..1", BLACK), ("-1..1", [-1, 0, 0, 0, 1, 0, 0, 0]), ("0..255", [0, 0, 0, 0, 255, 0, 0, 0]),
])
def test_opacity_stops_run_from_0_to_1_whatever_the_map(name, color_map):
    alpha = 1 - _cells([0.25, 0.5, 0.75], color_map=color_map, opacity_function=[0, 0, 1, 1])[:, 0] / 255

    assert np.abs(alpha - [0.25, 0.5, 0.75]).max() < 0.02


@pytest.mark.parametrize("color_map", [
    basic_color_maps.Jet, paraview_color_maps.Blue_Orange_divergent, paraview_color_maps.Cividis,
], ids=["Jet", "Blue_Orange_divergent", "Cividis"])
def test_the_documented_ramp_is_the_default_one(color_map):
    axis = np.linspace(-1, 1, 16)
    z, y, x = np.meshgrid(axis, axis, axis, indexing="ij")
    blob = np.exp(-3 * (x**2 + y**2 + z**2)).astype(np.float32)
    default = render(k3d.volume(blob, color_map=color_map, color_range=[0, 1]))
    given = render(k3d.volume(blob, color_map=color_map, color_range=[0, 1], opacity_function=[0, 0, 1, 1]))

    assert drawn(default) > 1000
    assert differing(default, given) <= 20


@pytest.mark.parametrize("make", [k3d.texture, k3d.volume_slice])
def test_a_nan_is_not_drawn(make):
    cells = _cells([0.0, 0.5, np.nan, 1.0], make, color_map=[0, 1, 0, 0, 1, 0, 0, 1])

    assert cells[2].tolist() == WHITE
    assert all(cells[i].tolist() != WHITE for i in (0, 1, 3))


VISIBLE = {"color_map": GREY, "opacity_function": [0, 1, 1, 1], "interpolation": False}


@pytest.mark.parametrize("make", [k3d.mip, k3d.volume])
@pytest.mark.parametrize("value, color_range", [(-900, [-1000, 200]), (0.5, [0, 1]), (0.5, [1, 0])])
def test_a_hidden_label_leaves_nothing_and_the_rest_alone(make, value, color_range):
    data = np.full((4, 4, 4), value, np.float32)
    mask = np.zeros((4, 4, 4), np.uint8)
    mask[..., 2:] = 1
    kwargs = dict(color_range=color_range, **VISIBLE)
    masked = render(make(data, mask=mask, mask_opacities=[1.0, 0.0], **kwargs), camera=TOP, lighting=0)
    plain = render(make(data, **kwargs), camera=TOP, lighting=0)

    assert pixel(masked, 0.2, 0.1).tolist() == WHITE
    assert np.abs(pixel(masked, -0.2, 0.1) - pixel(plain, -0.2, 0.1)).max() <= 2
    assert pixel(plain, -0.2, 0.1).tolist() != WHITE


def test_the_maximum_under_a_reversed_range_does_not_depend_on_the_side():
    layers = np.empty((4, 4, 4), np.float32)
    layers[:] = np.array([0.9, 0.6, 0.3, 0.1])[:, None, None]

    for data in (layers, layers[::-1]):
        image = render(k3d.mip(data, color_range=[1, 0], **VISIBLE), camera=TOP, lighting=0)

        # 0.9 is a tenth of the way from 1 to 0
        assert abs(pixel(image, 0.1, 0.1)[0] - 25) <= 3


def test_the_editor_draws_the_opacity_on_the_axis_of_the_map():
    prepare()
    stops = pytest.headless.browser.execute_async_script("""
        const done = arguments[arguments.length - 1];

        require(["k3d"], function (lib) {
            const node = document.createElement("div");
            document.body.appendChild(node);

            const editor = new lib.TransferFunctionEditor(node, {
                colorMap: [-1, 0, 0, 0, 1, 1, 1, 1], opacityFunction: [0, 0, 0.25, 1, 1, 0.5],
            }, function () {});
            const seen = [editor.getOpacityFunction()];

            editor.setOpacityFunction([0, 1, 1, 0]);
            seen.push(editor.getOpacityFunction());
            editor.setColorMap([0, 0, 0, 0, 10, 1, 1, 1]);
            seen.push(editor.getOpacityFunction());
            node.remove();
            done(seen);
        });
    """)

    assert stops == [[-1, 0, -0.5, 1, 1, 0.5], [-1, 1, 1, 0], [0, 1, 10, 0]]
