"""A renderer K3D does not have is refused in Python, not drawn as 'simple' without a word."""
import pytest
from traitlets import TraitError

import k3d


def test_an_unknown_renderer_is_refused_when_the_plot_is_made():
    with pytest.raises(TraitError, match="'simple', 'advanced' or 'cinematic'"):
        k3d.plot(renderer="pathtraced")


def test_an_unknown_renderer_is_refused_when_assigned_and_the_old_one_stays():
    plot = k3d.plot(renderer="advanced")

    with pytest.raises(TraitError, match="got 'raytraced'"):
        plot.renderer = "raytraced"

    assert plot.renderer == "advanced"


@pytest.mark.parametrize("name", ["simple", "advanced", "cinematic"])
def test_the_three_renderers_are_accepted(name):
    assert k3d.plot(renderer=name).renderer == name


def test_a_snapshot_with_an_unknown_renderer_loads_as_simple():
    plot = k3d.plot(renderer="advanced")

    with pytest.warns(UserWarning, match='unknown renderer "of_the_future"'):
        plot.set_plot_params({"renderer": "of_the_future"})

    assert plot.renderer == "simple"
