"""The attribute of a marching cubes surface is read at the place on the grid it was given for."""
import numpy as np
import pytest

import k3d

from .field_probe import TOP, differing, drawn, pixel, render

GREY = [0, 0, 0, 0, 1, 1, 1, 1]


def _plane(nodes, spacings, color_range=(0, 1)):
    """The plane z = 0 over x and y of -1..1, coloured by x given at the nodes (on 0..1)."""
    n = len(nodes)
    field = np.broadcast_to(np.linspace(-1, 1, 5)[:, None, None], (5, n, n)).astype(np.float32)
    values = np.broadcast_to(np.asarray(nodes)[None, None, :], field.shape).astype(np.float32)

    return k3d.marching_cubes(
        field, level=1e-4, attribute=values, color_map=GREY, color_range=list(color_range),
        bounds=[-1, 1, -1, 1, -1, 1], **({"spacings_x": np.diff(nodes).astype(np.float32)} if spacings else {}),
    )


@pytest.mark.parametrize("nodes, spacings", [
    (np.linspace(0, 1, 3), False),
    (np.linspace(0, 1, 9), False),
    (np.linspace(0, 1, 12) ** 3, True),
], ids=["3_nodes", "9_nodes", "uneven"])
def test_the_colour_is_the_attribute_at_that_place(nodes, spacings):
    image = render(_plane(nodes, spacings), camera=TOP, lighting=0)
    # every value past the range: the surface at its brightest
    white = render(_plane(nodes, spacings, (-2, -1)), camera=TOP, lighting=0)

    for x in (0.1, 0.3, 0.5, 0.7, 0.9):
        place = (2 * x - 1, 0.1)

        assert abs(pixel(image, *place)[0] / pixel(white, *place)[0] - x) < 0.03


AXIS = np.linspace(-1, 1, 20)
Z, Y, X = np.meshgrid(AXIS, AXIS, AXIS, indexing="ij")
BALL = (1 - np.sqrt(X**2 + Y**2 + Z**2)).astype(np.float32)


@pytest.mark.parametrize("opacity", [1.0, 0.5])
@pytest.mark.parametrize("sign", [1, -1], ids=["positive_inside", "negative_inside"])
def test_the_near_side_of_the_surface_is_the_one_seen(sign, opacity):
    # one colour everywhere: the picture of the same surface without an attribute
    plain = render(k3d.marching_cubes(sign * BALL, level=sign * 0.3, color=0xFF0000, opacity=opacity))
    red = render(k3d.marching_cubes(
        sign * BALL, level=sign * 0.3, attribute=np.ones_like(BALL), color_map=[0, 1, 0, 0, 1, 1, 0, 0],
        color_range=[0, 1], opacity=opacity))

    assert drawn(plain) > 1000
    assert differing(plain, red) <= 20

    # the camera stands at y < 0
    near = render(k3d.marching_cubes(
        sign * BALL, level=sign * 0.3, attribute=Y.astype(np.float32), color_map=[0, 1, 0, 0, 1, 0, 0, 1],
        color_range=[-0.05, 0.05], opacity=1.0), camera=[0, -3, 0, 0, 0, 0, 0, 0, 1])
    middle = near[near.shape[0] // 2, near.shape[1] // 2]

    assert middle[0] > middle[2]


def test_spacings_of_one_axis_do_not_wait_for_the_others():
    steps = np.linspace(1, 3, 19).astype(np.float32)
    even = np.ones(19, np.float32)
    alone = render(k3d.marching_cubes(BALL, level=0.3, spacings_x=steps))
    full = render(k3d.marching_cubes(BALL, level=0.3, spacings_x=steps, spacings_y=even, spacings_z=even))
    none = render(k3d.marching_cubes(BALL, level=0.3))

    assert differing(alone, full) <= 20
    assert differing(alone, none) > 200


@pytest.mark.parametrize("nodes, spacings", [
    (np.linspace(0, 1, 3), False),
    (np.linspace(0, 1, 12) ** 3, True),
], ids=["3_nodes", "uneven"])
def test_cinematic_reads_the_same_place(nodes, spacings):
    x, y = np.meshgrid(2 * nodes - 1, 2 * nodes - 1)
    n = len(nodes)
    corners = np.array([[j * n + i, j * n + i + 1, (j + 1) * n + i + 1, (j + 1) * n + i]
                        for j in range(n - 1) for i in range(n - 1)])
    # the same plane as a mesh, coloured by the same values at the same nodes
    twin = k3d.mesh(np.stack([x, y, 0 * x], axis=2).reshape(-1, 3).astype(np.float32),
                    np.concatenate([corners[:, [0, 1, 2]], corners[:, [0, 2, 3]]]), side="double",
                    attribute=((x + 1) / 2).ravel().astype(np.float32), color_map=GREY, color_range=[0, 1])

    def traced(obj):
        image = render(obj, camera=TOP, renderer="cinematic", cinematic_samples=4)

        return np.array([pixel(image, 2 * at - 1, 0.1)[0] for at in (0.1, 0.3, 0.5, 0.7, 0.9)])

    expected = traced(twin)

    assert np.ptp(expected) > 80
    assert np.abs(traced(_plane(nodes, spacings)) - expected).max() < 12
