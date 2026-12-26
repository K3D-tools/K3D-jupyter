"""The grid keeps its box when it is frozen or when everything is hidden for a while."""
import numpy as np
import pytest

import k3d

from .plot_compare import prepare

BOX = """
const box = { min: [Infinity, Infinity, Infinity], max: [-Infinity, -Infinity, -Infinity] };
K3DInstance.getWorld().gridScene.children.forEach((plane) => {
    if (!plane.geometry) { return; }
    plane.geometry.computeBoundingBox();
    ['x', 'y', 'z'].forEach((a, i) => {
        box.min[i] = Math.min(box.min[i], plane.geometry.boundingBox.min[a]);
        box.max[i] = Math.max(box.max[i], plane.geometry.boundingBox.max[a]);
    });
});
return box.min.concat(box.max);
"""


def grid_box():
    pytest.headless.sync(hold_until_refreshed=True)
    return np.array(pytest.headless.browser.execute_script(BOX))


@pytest.fixture
def cloud():
    prepare()
    # another test's grid is not one given here
    pytest.headless.browser.execute_script("K3DInstance.gridGiven = false")
    points = k3d.points(np.array([[0, 0, 0], [90, 80, 70]], np.float32), point_size=5)
    pytest.plot += points
    yield points
    pytest.plot.grid_auto_fit = True
    pytest.plot.grid = [-1, -1, -1, 1, 1, 1]


def test_a_grid_told_not_to_fit_stays_where_it_is(cloud):
    fitted = grid_box()
    assert fitted[3] > 80

    pytest.plot.grid_auto_fit = False
    np.testing.assert_allclose(grid_box(), fitted)

    pytest.plot.grid_color = 0xFF0000
    np.testing.assert_allclose(grid_box(), fitted)

    pytest.plot.grid = [0, 0, 0, 10, 10, 10]
    np.testing.assert_allclose(grid_box(), [0, 0, 0, 10, 10, 10], atol=1e-3)

    pytest.plot.grid = [-1, -1, -1, 1, 1, 1]
    np.testing.assert_allclose(grid_box(), [-1, -1, -1, 1, 1, 1], atol=1e-3)


def test_the_grid_waits_for_what_is_hidden(cloud):
    fitted = grid_box()

    cloud.visible = False
    np.testing.assert_allclose(grid_box(), fitted)

    cloud.visible = True
    np.testing.assert_allclose(grid_box(), fitted)

    pytest.plot -= cloud
    assert grid_box()[3] < 2


@pytest.mark.parametrize("scientific", [False, True])
def test_the_zero_of_the_legend_is_zero(scientific):
    prepare()
    values = np.linspace(-0.48, 0.48, 9, dtype=np.float32).reshape(3, 3)
    surface = k3d.surface(values * 0, attribute=values, color_map=k3d.matplotlib_color_maps.Jet)
    pytest.plot += surface
    pytest.plot.colorbar_object_id = surface.id
    pytest.plot.colorbar_scientific = scientific
    pytest.headless.sync(hold_until_refreshed=True)

    ticks = pytest.headless.browser.execute_script(
        "return [...document.querySelectorAll('.colorMapLegend text')].map((t) => t.textContent)"
    )

    assert "0.000" in ticks if scientific else "0.0" in ticks
    assert not [t for t in ticks if t.startswith("-0.0") and float(t) == 0 or "e-" in t]
