"""Planes of any length, the shadow of a mirrored or just loaded volume, a chunked space of one value."""
import numpy as np
import pytest

import k3d

from .live_edit import CAMERA, differing, image, ink, js, shot
from .test_chunked_volume import Source

BOX = [-1, 1, -1, 1, -1, 1]
GREY = [0, 0.6, 0.6, 0.6, 1, 0.6, 0.6, 0.6]
CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float32)
FACES = [[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
         [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]]
AXIS = np.arange(24, dtype=np.float32)
Z, Y, X = np.meshgrid(*[(AXIS + 0.5) / 12 - 1] * 3, indexing="ij")
PLATE_AND_BLOCK = ((Z < -0.6) | ((np.abs(X - 0.2) < 0.3) & (np.abs(Y) < 0.3) & (np.abs(Z + 0.05) < 0.12)))


@pytest.fixture(autouse=True)
def _no_jitter():
    js("window.randomMul = 0")
    yield
    js("delete window.randomMul")


def solid(kind, **kwargs):
    if kind == "mesh":
        return k3d.mesh(CORNERS, FACES, color=0xFF0000, side="double", **kwargs)

    data = np.ones((8, 8, 8), np.float32)
    window = {"color_map": GREY, "color_range": [0, 2], "bounds": BOX}

    if kind == "slice":
        return k3d.volume_slice(data, slice_x=-1, slice_y=4, slice_z=-1, **window)

    return k3d.volume(data, alpha_coef=300, samples=64, **window)


@pytest.mark.parametrize("kind", ["mesh", "volume", "slice", "slice_planes"])
def test_a_plane_cuts_where_its_equation_says_whatever_its_length(kind):
    pictures = []

    for length in (1, 2, 0.5):
        plane = [[0.6 * length, 0.8 * length, 0, 0.3 * length]]

        if kind == "slice_planes":
            pictures.append(shot(solid("mesh", slice_planes=plane)))
        else:
            pictures.append(shot(solid(kind), clipping_planes=plane))

    whole = shot(solid("mesh" if kind == "slice_planes" else kind))

    assert ink(pictures[0]) > 1000
    assert differing(whole, pictures[0]) > 500
    assert max(differing(p, pictures[0]) for p in pictures[1:]) < 50


def shadowed(data=PLATE_AND_BLOCK, shadow="on_demand", scale=(2, 2, 2)):
    return k3d.volume(data.astype(np.float32), shadow=shadow, shadow_res=64, color_range=[0, 1], color_map=GREY,
                      opacity_function=[0, 0, 0.3, 0, 0.35, 1, 1, 1], alpha_coef=300, samples=96,
                      model_matrix=np.diag([*scale, 1.0]))


def lit(obj):
    """Its shadow from a light aslant, whatever the camera."""
    shot(obj)
    js("const o = K3DInstance.getObjectById(arguments[0]); if (o.refreshLightMap) o.refreshLightMap([0.7, 0, -1]);",
       obj.id)

    return image()


def test_a_mirrored_volume_casts_its_shadow():
    plain, unlit = lit(shadowed()), lit(shadowed(shadow="off"))
    mirrored = lit(shadowed(PLATE_AND_BLOCK[:, :, ::-1], scale=(-2, 2, 2)))
    shade = differing(plain, unlit, level=20)

    assert shade > 300
    assert differing(mirrored, plain, level=20) < 0.1 * shade


def test_the_first_shadow_is_that_of_the_camera_set_with_the_volume():
    shot(k3d.points([[0, 0, 0]]))
    pytest.plot.camera = [-3, 3, 0.5, 0, 0, 0, 0, 0, 1]
    image()
    first = shot(shadowed())
    assert list(pytest.plot.camera) == CAMERA
    pytest.headless.shadow_map_update(pytest.plot.objects[0])
    again = image()

    assert ink(again) > 1000
    assert differing(first, again) < 50

    pytest.headless.shadow_map_update(pytest.plot.objects[0], [0.7, 0, -1])
    assert differing(image(), again) > 300


@pytest.mark.parametrize("factory", [
    lambda data: k3d.mip(data, color_map=GREY, color_range=[0, 2], samples=64),
    lambda data: k3d.volume_slice(data, slice_x=4, slice_y=4, slice_z=4, color_map=GREY, color_range=[0, 2]),
], ids=["mip", "slice"])
@pytest.mark.parametrize("held", [True, False], ids=["held", "bare"])
def test_a_chunked_space_of_one_value_is_drawn_as_the_dense_one(factory, held):
    source = Source((8, 8, 8), fill_value=1)

    if held:
        source.set_chunk((0, 1, 0), 1)

    expected = shot(factory(np.ones((8, 8, 8), np.float32)))

    assert ink(expected) > 1000
    assert differing(shot(factory(source)), expected) < 50
