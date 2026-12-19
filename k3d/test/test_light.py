"""k3d.light(): the light object, checked without a browser."""

import numpy as np
import pytest
from traitlets import TraitError

import k3d
from k3d.objects import Light, create_object, objects_map


def test_defaults():
    light = k3d.light()

    assert isinstance(light, Light)
    assert light.type == "Light"
    assert light.light_type == "point"
    np.testing.assert_array_equal(light.position, [0, 0, 1])
    np.testing.assert_array_equal(light.target, [0, 0, 0])
    assert light.color == 0xFFFFFF
    assert light.intensity == 1.0
    assert light.decay == 2.0
    assert light.distance == 0.0
    assert light.visible is True


@pytest.mark.parametrize("light_type", ["point", "spot", "directional", "area"])
def test_every_type(light_type):
    assert k3d.light(light_type).light_type == light_type


def test_type_is_case_insensitive():
    assert k3d.light("Spot").light_type == "spot"


@pytest.mark.parametrize("bad", [
    {"light_type": "laser"},
    {"intensity": -1.0},
    {"angle": 91.0},
    {"penumbra": 1.5},
    {"color": 0x1000000},
])
def test_rejects(bad):
    with pytest.raises(TraitError):
        k3d.light(**bad)


def test_parameters_reach_the_object():
    light = k3d.light("area", position=[1, 2, 3], target=[0, 0, 1], color=0xFF8000, intensity=12.5,
                      width=2.0, height=0.5, circular=True, visible_to_camera=True, name="softbox")

    np.testing.assert_array_equal(light.position, [1, 2, 3])
    np.testing.assert_array_equal(light.target, [0, 0, 1])
    assert (light.color, light.intensity, light.width, light.height) == (0xFF8000, 12.5, 2.0, 0.5)
    assert light.circular and light.visible_to_camera
    assert light.name == "softbox"


def test_spot_parameters():
    light = k3d.light("spot", angle=20, penumbra=0.25, radius=0.1, distance=5, decay=1)

    assert (light.angle, light.penumbra, light.radius, light.distance, light.decay) == (20, 0.25, 0.1, 5, 1)


def test_transform_arguments_move_it():
    light = k3d.light(position=[0, 0, 0], translation=[1, 2, 3])
    matrix = np.asarray(light.model_matrix, float).reshape(4, 4)

    np.testing.assert_allclose(matrix[:3, 3], [1, 2, 3])


def test_has_no_bounding_box():
    """A light far away must not pull the camera out to it."""
    plot = k3d.plot()
    plot += k3d.mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]])
    plot += k3d.light(position=[1000, 1000, 1000])

    assert k3d.light().get_bounding_box() is None
    assert np.asarray(plot.get_auto_grid()).max() < 1000


def test_time_series_intensity():
    light = k3d.light(intensity={0: 0.0, 1: 10.0})

    assert light.intensity == {0: 0.0, 1: 10.0}


def test_round_trips_through_create_object():
    assert objects_map["Light"] is Light

    light = k3d.light("spot", position=[1, 2, 3], intensity=7.0, angle=15.0)
    copy = create_object(light.get_binary())

    assert isinstance(copy, Light)
    assert copy.light_type == "spot"
    assert copy.intensity == 7.0
    assert copy.angle == 15.0
    np.testing.assert_array_equal(copy.position, [1, 2, 3])


def test_plot_accepts_and_removes_it():
    plot = k3d.plot()
    light = k3d.light()

    plot += light
    assert light in plot.objects

    plot -= light
    assert light not in plot.objects
