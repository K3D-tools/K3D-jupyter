"""Vectors and the vector field: where the arrows are, how they are coloured, what hides them."""
import numpy as np
import pytest

import k3d

from .live_edit import differing, image, ink, js, shot

ORIGINS = np.array([[-0.8, 0, 0], [0, 0.3, 0.4], [0.5, -0.3, 0.1]], np.float32)
VECTORS = np.array([[0.5, 0, 0.3], [0, 0.4, 0.5], [0.3, 0.3, 0.6]], np.float32)
FIELD = np.random.default_rng(1).random((3, 3, 4, 3)).astype(np.float32) - 0.3
FIELD_2D = FIELD[0, :, :, :2]
THICK = {"line_width": 0.03, "head_size": 2.0}


def field(data=FIELD, **kw):
    return k3d.vector_field(data, **{**THICK, **kw})


def colored(picture):
    """How many pixels are red, green, blue."""
    others = [np.delete(picture, c, axis=2).max(axis=2) for c in range(3)]

    return [int((picture[:, :, c] > others[c] + 60).sum()) for c in range(3)]


@pytest.mark.parametrize("data", [FIELD, FIELD_2D], ids=["3d", "2d"])
def test_a_field_is_placed_by_its_model_matrix(data):
    matrix = np.array([[0, -1, 0, 0.3], [1, 0, 0, -0.2], [0, 0, 0.5, 0.1], [0, 0, 0, 1]], np.float32)
    obj = field(data)
    shot(obj)
    obj.model_matrix = matrix
    live = image()
    placed = js("return K3DInstance.getObjectById(arguments[0]).matrixWorld.elements", obj.id)
    offset = np.eye(4)
    offset[:3, 3] = [-0.5, -0.5, 0 if data.ndim == 3 else -0.5]
    fresh = shot(field(data, model_matrix=matrix))

    np.testing.assert_allclose(np.reshape(placed, (4, 4)).T, obj.model_matrix @ offset, atol=1e-5)
    assert ink(fresh) > 300
    assert differing(live, fresh) == 0


def test_the_field_is_the_same_arrows_given_as_vectors():
    shape = FIELD.shape[:3]
    z, y, x = np.indices(shape).reshape(3, -1)
    origins = np.stack([x / shape[2], y / shape[1], z / shape[0]], axis=1) - 0.5
    vectors = FIELD.reshape(-1, 3) / 2 / max(shape)
    arrows = shot(k3d.vectors(origins.astype(np.float32), vectors.astype(np.float32), color=0xFF0000,
                              line_width=0.03, head_size=2.0 / max(shape)))

    assert ink(arrows) > 300
    assert differing(shot(field(color=0xFF0000)), arrows, level=40) < 0.02 * ink(arrows)


def test_a_field_without_colors_has_its_color():
    red = colored(shot(field(color=0xFF0000)))
    both = colored(shot(field(origin_color=0x00FF00, head_color=0x0000FF)))

    assert red[0] > 300 and red[1] == red[2] == 0
    assert both[1] > 50 and both[2] > 50 and both[0] == 0


def test_cinematic_draws_the_shafts():
    raster = shot(field(color=0xFF0000, use_head=False))
    traced = shot(field(color=0xFF0000, use_head=False), renderer="cinematic", cinematic_samples=2,
                  screenshot_scale=0.5)

    assert colored(raster)[0] > 300
    assert 4 * colored(traced)[0] > 0.4 * colored(raster)[0]


@pytest.mark.parametrize("kind", ["vectors", "vector_field"])
def test_colors_of_the_wrong_length_cost_only_themselves(kind):
    def arrows(**kw):
        if kind == "vectors":
            return k3d.vectors(ORIGINS, VECTORS, color=0xFF0000, **THICK, **kw)

        return field(color=0xFF0000, **kw)

    other = k3d.points([[0, 0, -0.5]], point_size=0.3, color=0x0000FF)
    plain = shot(other, arrows())

    assert colored(plain)[0] > 300
    assert differing(shot(other, arrows(colors=[0x00FF00])), plain) == 0


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_an_arrow_without_a_position_does_not_take_the_others(bad):
    whole = shot(k3d.vectors(ORIGINS, VECTORS, color=0xFF0000, **THICK), camera_auto_fit=True)
    broken = shot(
        k3d.vectors(np.concatenate([ORIGINS, [[bad, 0, 0]]]), np.concatenate([VECTORS, [[1, 0, 0]]]),
                    color=0xFF0000, **THICK),
        camera_auto_fit=True)
    data = FIELD.copy()
    data[1, 1, 1] = bad

    assert ink(whole) > 300
    assert differing(broken, whole) == 0
    assert ink(shot(field(data, color=0xFF0000), camera_auto_fit=True)) > 300


def test_no_vectors_leave_the_others_alone():
    others = [k3d.points([[0, 0, -0.5], [0, 0, 0.5]], point_size=0.3, color=0xFF0000)]
    alone = shot(*others)
    empty = np.zeros((0, 3), np.float32)

    assert ink(alone) > 500

    for use_head in (True, False):
        assert differing(shot(k3d.vectors(empty, empty, use_head=use_head), *others), alone) == 0


LABELS = """
return Array.from(K3DInstance.getWorld().overlayDOMNode.children)
    .filter((node) => node.textContent.includes('seen') && node.offsetParent !== null).length;
"""


def test_hidden_vectors_hide_their_labels():
    obj = k3d.vectors(ORIGINS, VECTORS, labels=["seen", "seen", "seen"])
    shot(obj)
    assert js(LABELS) == 3

    obj.visible = False
    image()
    assert js(LABELS) == 0

    obj.visible = True
    image()
    assert js(LABELS) == 3

    shot(k3d.vectors(ORIGINS, VECTORS, labels=["seen", "seen", "seen"], visible=False))
    assert js(LABELS) == 0
