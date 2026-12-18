"""Light through glass, and the fog's scattering anisotropy, in the cinematic renderer.

A shadow ray used to stop at the first opaque-looking surface, and a transmissive mesh is opaque to
that test: glass threw a full shadow, so a lamp behind a pane lit nothing past it - not the floor,
not the fog - and the pane itself stood dark against the lamp. Glass is now hidden from shadow
rays, upstream's path for it: the light goes through and the bsdf rays the surface refracts are
weighed by the share it stops, so nothing is counted twice.

The fog scattered with a fixed Henyey-Greenstein asymmetry of 0.85; a volume now carries it as
scattering_anisotropy, and an edit of it reaches the tracer without a rebuild.

Read from pixels: what changed is the light that arrives, and only the image shows it. Each test
compares images of one scene that differ in the one setting, so the margins are wide.
"""
import io

import numpy as np
import pytest
from PIL import Image

import k3d

from .plot_compare import prepare

FLOOR_V = np.array([[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]], dtype=np.float32)
FLOOR_I = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.uint32)


def _pane(z, half):
    # a closed thin slab, so refraction enters and leaves it like a pane of glass
    lo, hi = z - 0.02, z + 0.02
    v = np.array([[x, y, h] for h in (lo, hi) for x, y in ((-half, -half), (half, -half), (half, half), (-half, half))],
                 dtype=np.float32)
    i = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]], dtype=np.uint32)
    return v, i


def _mean():
    pytest.headless.sync(hold_until_refreshed=True)
    png = pytest.headless.get_screenshot()
    return np.asarray(Image.open(io.BytesIO(png)).convert('L'), dtype=float).mean()


def _dark_plot():
    prepare()
    plot = pytest.plot
    plot.renderer = "cinematic"
    plot.cinematic_samples = 32
    plot.cinematic_denoise = 0.0
    plot.lighting = 0.0
    plot.background_color = 0
    plot.grid_visible = False
    plot.camera = [0.0, -4.0, 3.0, 0.0, 0.0, 0.3, 0, 0, 1]
    return plot


def _floor_under_a_pane(transmission):
    plot = _dark_plot()
    plot += k3d.mesh(FLOOR_V, FLOOR_I, color=0xFFFFFF, roughness=1.0)
    if transmission is not None:
        v, i = _pane(1.2, 1.0)
        # the opaque pane black, so the light it catches does not count as light on the floor
        plot += k3d.mesh(v, i, color=0xFFFFFF if transmission else 0x000000, roughness=0.0 if transmission else 1.0,
                         transmission=transmission, ior=1.5, thickness=0.04)
    plot += k3d.light('point', position=[0, 0, 2.2], intensity=8.0)
    return _mean()


def test_glass_lets_a_lamp_light_what_is_behind_it():
    bare = _floor_under_a_pane(None)
    glass = _floor_under_a_pane(1.0)
    opaque = _floor_under_a_pane(0.0)

    assert bare > 5.0, "the lamp lights nothing even without a pane (mean %.2f): the scene is broken" % bare
    assert opaque < 0.5 * bare, (
        "an opaque pane over the lamp casts no shadow (mean %.2f against %.2f bare): the scene "
        "does not test what it claims" % (opaque, bare))
    assert glass > 0.7 * bare, (
        "a clear glass pane between the lamp and the floor leaves it at %.2f against %.2f bare: "
        "shadow rays still stop at glass" % (glass, bare))


def _fog(anisotropy, plot=None):
    if plot is None:
        plot = _dark_plot()
        fog = k3d.volume(np.ones((4, 4, 4), np.float32), color_map=[0.0, 1, 1, 1, 1.0, 1, 1, 1],
                         opacity_function=[0.0, 0.02, 1.0, 0.02], color_range=[0.0, 1.0], alpha_coef=5.0,
                         bounds=[-1.5, 1.5, -1.5, 1.5, 0.0, 3.0], interpolation=False,
                         scattering_anisotropy=anisotropy)
        plot += fog
        plot.colorbar_object_id = -1
        # the lamp beside the view: its light crosses the fog at right angles to the camera's rays
        plot += k3d.light('point', position=[1.2, 0.0, 1.0], intensity=8.0)
        return _mean(), fog
    plot.scattering_anisotropy = anisotropy
    return _mean(), plot


def test_fog_seen_from_the_side_brightens_as_it_scatters_more_evenly():
    forward, fog = _fog(0.85)
    even, _ = _fog(0.0)

    assert even > 1.5 * forward, (
        "fog lit across the view is %.2f with scattering_anisotropy 0 and %.2f with 0.85: the "
        "anisotropy does not reach the tracer" % (even, forward))


def test_an_anisotropy_edit_reaches_the_tracer():
    forward, fog = _fog(0.85)
    fog.scattering_anisotropy = 0.0
    even = _mean()

    assert even > 1.5 * forward, (
        "setting scattering_anisotropy from 0.85 to 0 left the fog at %.2f against %.2f: the "
        "edit did not reach the tracer" % (even, forward))
