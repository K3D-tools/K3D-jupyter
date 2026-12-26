"""Time series where something else than the drawing reads them: picking, legend, camera planes."""
import numpy as np
import pytest

import k3d

from .live_edit import image, ink, js, shot

OCTAHEDRON = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], np.float32)
FACES = np.array([[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]], np.uint32)
FIELD = np.random.default_rng(0).random((8, 8, 8)).astype(np.float32)

# what the object answers to a ray through a point of the world
PICK = """
    const world = K3DInstance.getWorld();
    const at = world.camera.position.clone().fromArray(arguments[1]).project(world.camera);
    let hits = [];
    world.raycaster.setFromCamera({ x: at.x, y: at.y }, world.camera);
    world.K3DObjects.traverse((o) => {
        if (o.interactions && o.K3DIdentifier === arguments[0]) { hits = o.interactions.intersect(world.raycaster); }
    });
    return hits.map((hit) => (hit.index === undefined ? hit.faceIndex : hit.index));
"""


def pick(obj, point):
    return js(PICK.replace("arguments[", "args[").replace("const world", "const args = arguments; const world", 1),
              obj.id, [float(v) for v in point])


@pytest.mark.parametrize("offset", [0, 20, 100])
def test_a_dot_is_as_wide_as_it_is_drawn_wherever_the_data_lie(offset):
    dots = np.array([[offset - 0.8, 0, 0], [offset, 0, 0], [offset + 0.8, 0, 0]], np.float32)
    obj = k3d.points(dots, point_size=6, shader="dot", click_callback=lambda *_: None)
    shot(obj)
    pytest.plot.camera = [offset, -4, 0, offset, 0, 0, 0, 0, 1]
    image()

    assert [pick(obj, dot) for dot in dots] == [[0], [1], [2]]
    assert pick(obj, [offset + 0.3, 0, 0.6]) == []


def test_a_section_answers_when_the_indices_are_a_series():
    def face(indices):
        obj = k3d.mesh(OCTAHEDRON, indices, slice_planes=[[0, 0, 1, 0.05]], click_callback=lambda *_: None)
        shot(obj)

        return pick(obj, [-0.475, -0.475, -0.05])

    assert face(FACES) != []
    assert face({"0": FACES, "1": FACES}) == face(FACES)


def test_the_legend_of_two_channels_is_the_same_for_a_series():
    color_map = np.array([0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 1, 1, 1, 1], np.float32)
    volume = [FIELD, 1 - FIELD]

    def stops(data):
        obj = k3d.volume_slice(data, slice_z=4, color_map=color_map, color_range=[0, 1])
        obj.color_range = [0, 1]
        shot(obj)
        pytest.plot.colorbar_object_id = obj.id
        image()

        return js("return Array.from(document.querySelectorAll('.colorMapLegend stop'))"
                  ".map((s) => s.getAttribute('stop-color'))")

    assert len(stops(volume)) >= 2
    assert stops({"0": volume, "1": volume}) == stops(volume)


def test_a_scene_shrinking_in_time_stays_in_sight():
    big, small = np.diag([1000, 1000, 1000, 1]), np.diag([0.01, 0.01, 0.01, 1])

    def look(size):
        pytest.plot.camera = [2 * size, -3 * size, 1.2 * size, 0, 0, 0, 0, 0, 1]

    shot(k3d.mesh(OCTAHEDRON, FACES, color=0xFF0000, model_matrix={"0": big, "1": small}))
    look(1000)
    start = image()
    look(0.01)
    pytest.plot.time = 1.0
    end = image()
    look(1000)
    pytest.plot.time = 0.0

    assert ink(end) > 500
    np.testing.assert_array_equal(image(), start)


def test_a_shrunken_scene_seen_from_afar_keeps_its_depth():
    frames = {"0": np.diag([1, 1, 1, 1]), "1": np.diag([0.09, 0.09, 0.09, 1])}
    shells = [k3d.mesh(OCTAHEDRON * size, FACES, color=color, model_matrix=frames)
              for size, color in ((1.0, 0x0000FF), (0.99, 0xFF0000))]
    shot(*shells, grid_visible=True)
    pytest.plot.time = 1.0
    near = js("return K3DInstance.getWorld().camera.near")
    image()

    assert js("return K3DInstance.getWorld().camera.near") == pytest.approx(near)


def test_a_texture_takes_its_attribute_as_a_series():
    frames = [np.eye(4, dtype=np.float32), 1 - np.eye(4, dtype=np.float32)]
    make = lambda data: k3d.texture(attribute=data, color_range=[0, 1], color_map=k3d.colormaps.basic_color_maps.Jet)  # noqa: E731
    fresh = [shot(make(frame)) for frame in (frames[0], (frames[0] + frames[1]) / 2, frames[1])]
    series = make({"0": frames[0], "1": frames[1].tolist()})
    shot(series)

    for t, expected in zip((0.0, 0.5, 1.0), fresh):
        pytest.plot.time = t
        np.testing.assert_array_equal(image(), expected)

    assert not np.array_equal(fresh[0], fresh[2])


def test_an_arrow_without_a_length_is_not_drawn():
    zero, one = np.zeros((1, 3), np.float32), np.ones((1, 3), np.float32)
    both = np.concatenate([zero, one * 0.3])

    assert ink(shot(k3d.vectors(zero, zero, head_size=3))) == 0
    assert ink(shot(k3d.vector_field(np.zeros((3, 3, 3, 3), np.float32)))) == 0
    np.testing.assert_array_equal(shot(k3d.vectors(np.concatenate([zero, zero]), both)),
                                  shot(k3d.vectors(zero, one * 0.3)))


STL = ("solid a\nfacet normal 0 0 1\nouter loop\nvertex 0 0 0\nvertex 1 0 0\nvertex 0 0 1\nendloop\nendfacet\n"
       "endsolid a\n")


def test_an_stl_in_capitals_is_the_same_mesh():
    lower = shot(k3d.stl(STL))

    assert ink(lower) > 100
    np.testing.assert_array_equal(shot(k3d.stl(STL.upper())), lower)
