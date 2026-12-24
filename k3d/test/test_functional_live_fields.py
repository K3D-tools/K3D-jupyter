"""A field or mesh edited live is the object built from scratch with the same values."""
import numpy as np
import pytest

import k3d
from k3d.colormaps import matplotlib_color_maps

from .field_probe import SLANTED, capture, differing, drawn, render

JET, VIRIDIS = matplotlib_color_maps.Jet, matplotlib_color_maps.Viridis
BOX = {"bounds": [-1, 1, -1, 1, -1, 1]}
AXIS = np.linspace(-1, 1, 16)
Z, Y, X = np.meshgrid(AXIS, AXIS, AXIS, indexing="ij")
BLOB = np.exp(-3 * (X**2 + Y**2 + Z**2)).astype(np.float32)
VERTICES = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], np.float32)
INDICES = np.array([[0, 1, 2], [0, 2, 3]], np.uint32)
RAMP = np.array([0.0, 0.2, 1.0, 1.0], np.float32)
NOTHING = np.zeros(0, np.float32)


def _volume(**kwargs):
    return k3d.volume(BLOB, **{**{"color_map": JET, "color_range": [0, 1], "opacity_function": []}, **BOX, **kwargs})


def _mip(**kwargs):
    return k3d.mip(BLOB, **{**{"color_map": JET, "color_range": [0, 1], "opacity_function": []}, **BOX, **kwargs})


def _slice(**kwargs):
    return k3d.volume_slice(BLOB, **{**{"color_map": JET, "color_range": [0, 1], "slice_z": 8}, **BOX, **kwargs})


def _cubes(**kwargs):
    given = {"level": 0.4, "attribute": X.astype(np.float32), "color_map": VIRIDIS, "color_range": [-1, 1]}
    return k3d.marching_cubes(BLOB, **{**given, **BOX, **kwargs})


def _mesh(**kwargs):
    given = {"side": "double", "attribute": VERTICES[:, 0], "color_map": JET, "color_range": [-1, 1]}
    return k3d.mesh(VERTICES, INDICES, **{**given, **kwargs})


def _volume_mesh(**kwargs):
    return _mesh(volume_bounds=[-1, 1, -1, 1, -1, 1], color_range=[0, 1], **kwargs)


def _surface(**kwargs):
    given = {"heights": np.zeros((9, 9), np.float32), "bounds": [-1, 1, -1, 1]}
    return k3d.surface(**{**given, **kwargs})


EDITS = {
    "volume_color_map": (_volume, {}, {"color_map": VIRIDIS}),
    "volume_opacity_function_cleared": (_volume, {"opacity_function": [0, 0, 1, 0.5]}, {"opacity_function": NOTHING}),
    "mip_color_map": (_mip, {}, {"color_map": VIRIDIS}),
    "mip_opacity_function_cleared": (_mip, {"opacity_function": [0, 0, 1, 0.5]}, {"opacity_function": NOTHING}),
    "slice_opacity": (_slice, {}, {"opacity": 0.5}),
    "slice_opacity_function": (_slice, {}, {"opacity_function": RAMP}),
    "slice_opacity_function_cleared": (_slice, {"opacity_function": RAMP}, {"opacity_function": NOTHING}),
    "marching_cubes_opacity": (_cubes, {}, {"opacity": 0.4}),
    "marching_cubes_opacity_back": (_cubes, {"opacity": 0.4}, {"opacity": 1.0}),
    "marching_cubes_opacity_function": (_cubes, {}, {"opacity_function": RAMP}),
    "marching_cubes_opacity_function_cleared": (_cubes, {"opacity_function": RAMP}, {"opacity_function": NOTHING}),
    "mesh_opacity_function": (_mesh, {}, {"opacity_function": RAMP}),
    "mesh_opacity_function_cleared": (_mesh, {"opacity_function": RAMP}, {"opacity_function": NOTHING}),
    "mesh_volume_given": (_volume_mesh, {}, {"volume": BLOB}),
    "mesh_volume_taken": (_volume_mesh, {"volume": BLOB}, {"volume": NOTHING}),
    "mesh_volume_opacity_function_cleared": (
        _volume_mesh, {"volume": BLOB, "opacity_function": RAMP}, {"opacity_function": NOTHING}),
}


def _material(obj):
    return pytest.headless.browser.execute_script(
        "const m = K3DInstance.getObjectById(arguments[0]).material;"
        "return [m.side, m.transparent, m.depthWrite];",
        obj.id,
    )


@pytest.mark.parametrize("name", list(EDITS))
def test_a_live_edit_is_a_fresh_object(name):
    build, before, after = EDITS[name]
    final = build(**{**before, **after})
    fresh = render(final)
    material = _material(final)
    obj = build(**before)
    first = render(obj)

    for key, value in after.items():
        setattr(obj, key, value)

    live = capture()

    assert drawn(fresh) > 300
    # the edit is one that shows, or the test proves nothing
    assert differing(first, fresh) > 100
    assert differing(live, fresh) <= 20
    # blending without anything behind the object is invisible in the picture
    assert _material(obj) == material


@pytest.mark.parametrize("key, value", [("slice_z", 3), ("opacity", 0.5), ("color_map", VIRIDIS)])
def test_a_slice_through_a_volume_series_takes_edits(key, value):
    series = {"0": BLOB, "1": BLOB[::-1] * 0.5}
    fresh = render(_slice(**{key: value}))
    obj = _slice()
    obj.volume = series
    render(obj)
    setattr(obj, key, value)

    assert differing(capture(), fresh) == 0


def _sphere(obj):
    return pytest.headless.browser.execute_script(
        "const s = K3DInstance.getObjectById(arguments[0]).geometry.boundingSphere;"
        "return s.center.toArray().concat(s.radius);",
        obj.id,
    )


def test_a_moved_slice_is_culled_by_where_it_is():
    fresh = _slice(slice_z=14)
    render(fresh)
    want = _sphere(fresh)
    obj = _slice(slice_z=1)
    render(obj)
    obj.slice_z = 14
    capture()

    assert np.allclose(_sphere(obj), want)


def test_a_slice_follows_its_volume_series():
    later = render(k3d.volume_slice(BLOB * 0.5, color_map=JET, color_range=[0, 1], slice_z=8, **BOX))
    obj = _slice()
    obj.volume = {"0": BLOB, "1": BLOB * 0.5}
    render(obj)
    pytest.plot.time = 1.0
    moment = capture()
    pytest.plot.time = 0.0

    assert differing(moment, later) == 0


CLICKS = """
const hits = [];
const id = K3DInstance.on(K3DInstance.events.OBJECT_CLICKED, (p) => hits.push(p.position));
for (let y = -0.9; y < 1; y += 0.1) {
    for (let x = -0.9; x < 1; x += 0.1) {
        K3DInstance.dispatch(K3DInstance.events.MOUSE_CLICK, { x, y });
    }
}
K3DInstance.off(K3DInstance.events.OBJECT_CLICKED, id);
return hits.map((p) => p.map((v) => Math.round(v * 1000) / 1000));
"""


@pytest.mark.parametrize("build, key, value", [
    (_mesh, "vertices", VERTICES * 0.4 + np.array([0, 0, 0.6], np.float32)),
    (_volume_mesh, "vertices", VERTICES * 0.4 + np.array([0, 0, 0.6], np.float32)),
    (_surface, "heights", np.full((9, 9), 0.6, np.float32)),
    (_slice, "slice_z", 13),
], ids=["mesh", "mesh_volume", "surface", "slice"])
def test_a_click_after_a_live_edit_meets_the_new_geometry(build, key, value):
    extra = {"volume": BLOB} if build is _volume_mesh else {}

    def clicks(obj):
        obj.click_callback = lambda params: None
        render(obj, camera=SLANTED)
        # prepare() puts the page back into 'view'
        pytest.headless.browser.execute_script("K3DInstance.setViewMode('callback');")
        # a change through update(), after the picking tree was built
        setattr(obj, key, value)
        capture()
        return pytest.headless.browser.execute_script(CLICKS)

    try:
        live = build(**extra)
        first = build(**extra)
        setattr(first, key, value)
        got = clicks(live)
        want = clicks(first)
    finally:
        pytest.headless.browser.execute_script("K3DInstance.setViewMode('view');")

    assert len(want) > 5
    assert got == want


SLICE_PLANES = """
const done = arguments[arguments.length - 1];
const json = K3DInstance.getWorld().ObjectsListJson[arguments[0]];
const planes = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0.25]);
const type = K3DInstance.Provider.Objects.Mesh;
const read = (o) => [o.material.uniforms.slicePlanesCount.value,
    o.material.uniforms.slicePlanes.value.slice(0, 2).map((p) => p.toArray())];
const config = Object.assign({}, json, { slice_planes: { data: planes, shape: [2, 4] } });

type.create(config, K3DInstance).then((o) => {
    const created = read(o);
    const moved = { data: Float32Array.of(0, 0, 1, 0.5, 0, 1, 0, 0.75), shape: [2, 4] };
    const updated = type.update(Object.assign({}, config, { slice_planes: moved }), { slice_planes: moved }, o,
        K3DInstance);
    done([created, Boolean(updated), read(o)]);
}).catch((e) => done(String(e)));
"""


def test_slice_planes_sent_as_an_array_are_the_nested_list():
    obj = _mesh()
    render(obj)
    created, updated, moved = pytest.headless.browser.execute_async_script(SLICE_PLANES, obj.id)

    assert created == [2, [[1, 0, 0, 0], [0, 1, 0, 0.25]]]
    assert updated
    assert moved == [2, [[0, 0, 1, 0.5], [0, 1, 0, 0.75]]]
