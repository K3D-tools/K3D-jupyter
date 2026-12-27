"""What a cloud of points is made of, in every shader, given at once or edited live."""
import numpy as np
import pytest

import k3d

from .live_edit import differing, image, ink, js, shot

POSITIONS = np.array([[-0.8, 0, 0], [0, 0.3, 0.4], [0.8, -0.3, 0.1]], np.float32)
VALUES = np.array([0, 0.5, 1], np.float32)
COLORS = np.array([0xFF0000, 0x00FF00, 0x0000FF], np.uint32)
MAP = k3d.matplotlib_color_maps.Viridis
SHADERS = ["dot", "flat", "3d", "mesh"]
MAPPED = {"attribute": VALUES, "color_map": MAP, "color_range": [0.0, 1.0]}


def points(positions=POSITIONS, shader="3d", **kw):
    size = kw.pop("point_size", 12.0 if shader == "dot" else 0.3)

    return k3d.points(np.asarray(positions, np.float32), point_size=size, shader=shader, **kw)


EDITS = {
    "positions": ({}, {"positions": -POSITIONS}),
    "more_positions": ({}, {"positions": np.concatenate([POSITIONS, -POSITIONS])}),
    "point_size": ({}, {"point_size": 0.15}),
    "point_sizes": ({}, {"point_sizes": [0.1, 0.0, 0.5]}),
    "color": ({"colors": COLORS}, {"color": 0x808080}),
    "colors": ({"color": 0xFF00FF}, {"colors": COLORS}),
    "color_and_colors": ({"color": 0xFF00FF}, {"color": 0x808080, "colors": COLORS}),
    "no_colors": ({"colors": COLORS, "color": 0xFF0000}, {"colors": np.zeros(0, np.uint32)}),
    "attribute": (MAPPED, {"attribute": VALUES[::-1].copy()}),
    "range": (MAPPED, {"color_range": [-1.0, 1.0]}),
    "map": (MAPPED, {"color_map": k3d.matplotlib_color_maps.Reds}),
    "opacity_function": (MAPPED, {"opacity_function": np.array([0, 0, 1, 1], np.float32)}),
    "opaque_again": (
        {**MAPPED, "opacity_function": np.array([0, 0, 1, 1], np.float32)},
        {"opacity_function": np.array([0, 1, 1, 1], np.float32)},
    ),
    "opacities": ({}, {"opacities": [0.2, 0.6, 1.0]}),
    "opacity": (MAPPED, {"opacity": 0.5}),
    "shader_and_positions": ({}, {"shader": "other", "positions": -POSITIONS}),
}


@pytest.mark.parametrize("edit", list(EDITS))
@pytest.mark.parametrize("shader", ["dot", "3d", "mesh"])
def test_a_live_edit_draws_what_fresh_points_do(shader, edit):
    before, after = EDITS[edit]
    after = dict(after)

    if "shader" in after:
        after["shader"] = {"3d": "mesh", "mesh": "3d", "dot": "flat"}[shader]

    if edit == "shader_and_positions":
        # pixels to a world size
        after["point_size"] = 0.3
    elif shader == "dot":
        after = {k: np.multiply(v, 40.0) if k.startswith("point_size") else v for k, v in after.items()}

    obj = points(shader=shader, **before)
    size = obj.point_size
    shot(obj)

    for name, value in after.items():
        setattr(obj, name, value)

    live = image()
    fresh = shot(points(**{"shader": shader, "point_size": size, **before, **after}))

    assert ink(fresh) > 100
    assert differing(live, fresh) == 0


@pytest.mark.parametrize("shader", SHADERS)
def test_mirrored_points_are_drawn(shader):
    mirrored = shot(points(shader=shader, scaling=[-1, 1, 1]))
    expected = shot(points(POSITIONS * [-1, 1, 1], shader=shader))

    assert ink(expected) > 100
    assert differing(mirrored, expected, level=40) < 0.02 * ink(expected)


@pytest.mark.parametrize("shader", SHADERS)
def test_an_opacity_function_hides_what_it_makes_clear(shader):
    # the values run 0, 0.5, 1 and so do their alphas
    drawn = shot(points(shader=shader, opacity_function=[0, 0, 1, 1], **MAPPED))
    visible = shot(points(POSITIONS[1:], shader=shader, opacity_function=[0, 0, 1, 1],
                          **{**MAPPED, "attribute": VALUES[1:]}))

    assert ink(visible) > 100
    assert differing(drawn, visible) == 0


@pytest.mark.parametrize("shader", SHADERS)
@pytest.mark.parametrize("trait", ["attribute", "opacities", "point_sizes"])
def test_a_wrong_length_costs_only_itself(trait, shader):
    other = k3d.line([[-1, 0, -0.6], [1, 0, -0.6]], color=0xFF0000, shader="thick", width=0.05)
    given = {**MAPPED, "attribute": VALUES[:2]} if trait == "attribute" else {
        trait: {"opacities": [0.5, 0.5], "point_sizes": [0.1, 0.1]}[trait]}
    plain = shot(other, points(shader=shader, color=0x0000FF))

    assert ink(plain) > 300
    assert differing(shot(other, points(shader=shader, color=0x0000FF, **given)), plain) == 0


CAMERA_STATE = """
const {camera, controls} = K3DInstance.getWorld();

return [...camera.position.toArray(), camera.near, camera.far];
"""


@pytest.mark.parametrize("live", [False, True], ids=["fresh", "live"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
@pytest.mark.parametrize("shader", SHADERS)
def test_a_point_without_a_position_does_not_move_the_camera(shader, bad, live):
    broken = np.concatenate([POSITIONS, [[bad, 0, 0]]]).astype(np.float32)
    whole = np.concatenate([POSITIONS, POSITIONS[:1]]).astype(np.float32)

    clean = shot(points(whole, shader=shader), camera_auto_fit=True)
    state = js(CAMERA_STATE)
    obj = points(whole if live else broken, shader=shader)
    drawn = shot(obj, camera_auto_fit=True)

    if live:
        obj.positions = broken
        drawn = image()

    assert ink(clean) > 100
    np.testing.assert_allclose(js(CAMERA_STATE), state, rtol=1e-5)
    assert differing(drawn, clean) == 0


PICK = """
const world = K3DInstance.getWorld();
const object = K3DInstance.getObjectById(arguments[0]);
const [x, y, z] = arguments[1];
const point = world.camera.position.clone().set(x, y, z).project(world.camera);

world.raycaster.setFromCamera(point, world.camera);

return object.interactions.intersect(world.raycaster).map((hit) => hit.index);
"""


@pytest.mark.parametrize("shader", ["3d", "mesh"])
def test_picking_follows_a_live_edit(shader):
    obj = points(np.concatenate([POSITIONS, [[np.nan, 0, 0]]]), shader=shader)
    shot(obj)
    obj.positions = np.concatenate([-POSITIONS, [[np.nan, 0, 0]]]).astype(np.float32)
    image()
    obj.click_callback = lambda params: None
    image()

    try:
        for index in range(3):
            assert js(PICK, obj.id, (-POSITIONS[index]).tolist()) == [index]

        obj.positions = np.concatenate([POSITIONS, [[np.nan, 0, 0]]]).astype(np.float32)
        image()

        for index in range(3):
            assert js(PICK, obj.id, POSITIONS[index].tolist()) == [index]
    finally:
        obj.click_callback = None


def test_cinematic_sizes_a_mesh_point_as_the_raster_does():
    obj = points([[-0.8, 0, 0], [0.8, 0, 0]], shader="mesh", point_size=0.3, point_sizes=[0.3, 0.6],
                 color=0xFF0000)
    areas = []

    for renderer in ("simple", "cinematic"):
        picture = shot(obj, renderer=renderer, cinematic_samples=2, screenshot_scale=0.5)
        spheres = np.abs(picture - picture[0, 0]).max(axis=2) > 60
        middle = spheres.shape[1] // 2
        areas.append([spheres[:, :middle].sum(), spheres[:, middle:].sum()])

    np.testing.assert_allclose(areas[1], areas[0], rtol=0.15)
