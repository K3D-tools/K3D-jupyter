"""How much work an edit or a time step makes, counted rather than timed."""
import numpy as np
import pytest

import k3d

from .live_edit import image, js, shot
from .plot_compare import prepare

PATH = np.random.default_rng(0).random((30, 3)).astype(np.float32) - 0.5
TRIANGLE = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
RED_GREEN = np.array([0, 1, 0, 0, 1, 0, 1, 0], np.float32)
BLUE_YELLOW = np.array([0, 0, 0, 1, 1, 1, 1, 0], np.float32)

COUNT_READS = """
    const done = arguments[0], keys = Object.keys;
    let calls = 0;
    Object.keys = (o) => { calls += 1; return keys(o); };
    const moved = K3DInstance.setTime(0.3);
    Object.keys = keys;
    moved.then(() => done(calls));
"""


def reads_of_a_time_step(count):
    prepare()
    for i in range(count):
        pytest.plot += k3d.mesh({"0": TRIANGLE + i, "1": TRIANGLE + i + 0.5}, [[0, 1, 2]])
    pytest.headless.sync(hold_until_refreshed=True)

    return pytest.headless.browser.execute_async_script(COUNT_READS)


def test_a_time_step_grows_with_the_number_of_objects_and_not_with_its_square():
    few, many = reads_of_a_time_step(10), reads_of_a_time_step(40)

    assert many < few * 5


GEOMETRY = """
    let found = null;
    K3DInstance.getObjectById(arguments[0]).traverse((o) => {
        found = found || (o.geometry && o.geometry.attributes);
    });
    return Object.keys(found).map((name) => name + (found[name].data || found[name]).version);
"""


@pytest.mark.parametrize("shader", ["simple", "thick"])
@pytest.mark.parametrize("kind", ["line", "lines"])
def test_a_color_map_edit_leaves_the_geometry(kind, shader):
    def make(color_map):
        kwargs = {"attribute": np.linspace(0, 1, 30), "color_map": color_map, "shader": shader, "width": 0.05}

        return k3d.line(PATH, **kwargs) if kind == "line" else k3d.lines(PATH, np.arange(30).reshape(10, 3), **kwargs)

    fresh = shot(make(BLUE_YELLOW))
    obj = make(RED_GREEN)
    shot(obj)
    before = js(GEOMETRY, obj.id)
    obj.color_map = BLUE_YELLOW

    np.testing.assert_array_equal(image(), fresh)
    assert js(GEOMETRY, obj.id) == before


def test_an_attribute_edit_of_a_thick_line_still_arrives():
    make = lambda values: k3d.line(PATH, attribute=values, color_range=[0, 1], color_map=RED_GREEN, width=0.05)  # noqa: E731
    fresh = shot(make(np.linspace(1, 0, 30)))
    obj = make(np.linspace(0, 1, 30))
    shot(obj)
    obj.attribute = np.linspace(1, 0, 30).astype(np.float32)

    np.testing.assert_array_equal(image(), fresh)


@pytest.mark.parametrize("trait", ["color", "model_matrix"])
def test_edits_of_many_objects_look_at_the_whole_scene_a_few_times(trait):
    prepare()
    meshes = [k3d.mesh(TRIANGLE + i, [[0, 1, 2]]) for i in range(30)]
    for mesh in meshes:
        pytest.plot += mesh
    pytest.headless.sync(hold_until_refreshed=True)
    js("""
        window.boxes = 0;
        window.outdated = K3DInstance.sceneDataOutdated;
        K3DInstance.sceneDataOutdated = () => { window.boxes += 1; return window.outdated(); };
    """)

    try:
        for mesh in meshes:
            setattr(mesh, trait, 0xFF0000 if trait == "color" else k3d.transform(translation=[0, 0, 5]).model_matrix)
        pytest.headless.sync(hold_until_refreshed=True)
        looked = js("return window.boxes")
    finally:
        js("K3DInstance.sceneDataOutdated = window.outdated")

    # the sync itself looks once
    assert looked <= (1 if trait == "color" else 5)
