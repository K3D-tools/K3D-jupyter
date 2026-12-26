"""Edits of a path traced volume: the picture after one is the picture of a plot built that way.

The parameters of the medium were handed to the tracer with a new scene only, so an edit that keeps
the scene restarted the accumulation on the old ones; it also wrote the volume's roughness into the
material the gas events report, which brightened the fog.
"""
import io

import numpy as np
import pytest
from PIL import Image

import k3d

from .plot_compare import prepare

START = {"scattering_anisotropy": 0.85, "alpha_coef": 5.0, "color_range": [0.0, 1.0], "light_scale": 1.0}
VALUES = np.linspace(0, 1, 4 ** 3, dtype=np.float32).reshape(4, 4, 4)


def _fog(**fields):
    prepare()
    plot = pytest.plot
    plot.renderer = "cinematic"
    plot.cinematic_samples = 16
    plot.cinematic_denoise = 0.0
    plot.lighting = 0.0
    plot.background_color = 0
    plot.grid_visible = False
    plot.axes_helper = 0
    plot.colorbar_object_id = 0
    plot.camera = [0.0, -4.0, 3.0, 0.0, 0.0, 0.3, 0, 0, 1]

    fog = k3d.volume(VALUES, color_map=[0.0, 1, 1, 1, 1.0, 1, 1, 1], opacity_function=[0.0, 0.0, 1.0, 0.1],
                     bounds=[-1.5, 1.5, -1.5, 1.5, 0.0, 3.0], **dict(START, **fields))
    plot += fog
    plot += k3d.light('point', position=[1.2, 0.0, 1.0], intensity=20.0)

    return fog


def _pixels():
    pytest.headless.sync(hold_until_refreshed=True)

    return np.asarray(Image.open(io.BytesIO(pytest.headless.get_screenshot())).convert('L'), dtype=float)


def _difference(a, b):
    return np.abs(a - b).mean() / max(a.mean(), b.mean())


@pytest.mark.parametrize("field, value", [
    ("scattering_anisotropy", 0.0), ("alpha_coef", 20.0), ("color_range", [0.0, 0.5]), ("light_scale", 0.3)])
def test_an_edit_gives_the_picture_of_a_fresh_plot(field, value):
    fog = _fog()
    before = _pixels()
    setattr(fog, field, value)
    edited = _pixels()
    _fog(**{field: value})
    fresh = _pixels()

    assert _difference(before, fresh) > 0.1, "%s changes nothing here: the scene proves nothing" % field
    assert _difference(edited, fresh) < 0.02, (
        "after an edit of %s the fog is %.2f bright, in a plot built with it %.2f (%.2f before)" % (
            field, edited.mean(), fresh.mean(), before.mean()))
