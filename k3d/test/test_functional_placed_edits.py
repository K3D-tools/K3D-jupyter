"""Edits of texts, voxels and lights that used to depend on where the object stood before."""
import numpy as np
import pytest

import k3d

from .live_edit import differing, image, ink, js, shot

MATRIX = np.array([[2, 0, 0, 0.4], [0, 0, -1, 0.2], [0, 1, 0, 0.1], [0, 0, 0, 1]], np.float32)
VOXELS = np.ones((3, 3, 3), np.uint8)
VOXELS[1:, 1, 1] = 0


def texture_text(text="abc", position=(0, 0, 0), **kw):
    return k3d.texture_text(text, position=list(position), color=0xFF0000, **{"size": 0.8, **kw})


EDITS = {
    "position": {"position": [0.3, 0.1, -0.2]},
    "size": {"size": 0.4},
    "model_matrix": {"model_matrix": np.diag(np.float32([1.5, 1.5, 1.5, 1]))},
    "more_texts": {"text": ["ab", "cd"], "position": [0.3, 0, 0, -0.3, 0, 0]},
}


@pytest.mark.parametrize("matrix", [np.eye(4, dtype=np.float32), MATRIX], ids=["plain", "placed"])
@pytest.mark.parametrize("edit", list(EDITS))
def test_a_live_edit_of_texture_text(edit, matrix):
    fresh = shot(texture_text(**{"model_matrix": matrix, **EDITS[edit]}))
    obj = texture_text(model_matrix=matrix)
    shot(obj)

    for name, value in EDITS[edit].items():
        setattr(obj, name, value)

    assert ink(fresh) > 100
    assert differing(image(), fresh) == 0


@pytest.mark.parametrize("size", [0.5, 3.0])
def test_the_box_of_texture_text_is_its_size(size):
    shot(texture_text(size=size))
    box = js("const {min, max} = K3DInstance.getSceneBoundingBox(); return max.sub(min).toArray();")

    np.testing.assert_allclose(box, [size] * 3, rtol=1e-5)


def test_cinematic_sizes_texture_text_as_the_raster_does():
    kwargs = {"model_matrix": np.diag(np.float32([2, 2, 2, 1])), "size": 0.4}
    raster = shot(texture_text(**kwargs))
    traced = shot(texture_text(**kwargs), renderer="cinematic", cinematic_samples=4,
                  screenshot_scale=0.5)

    def height(picture):
        rows = (picture[:, :, 0] > picture[:, :, 1] + 80).any(axis=1).nonzero()[0]
        return rows[-1] - rows[0]

    assert height(raster) > 20
    # a text is upright on the screen, as a sprite is
    np.testing.assert_allclose(2 * height(traced), height(raster), rtol=0.2)


VOXEL_KINDS = {
    "voxels": lambda **kw: k3d.voxels(VOXELS, color_map=[0xFFCC00], **kw),
    "sparse_voxels": lambda **kw: k3d.sparse_voxels(
        np.array([[0, 0, 0, 1], [1, 1, 1, 1], [2, 2, 1, 1]], np.uint16), [3, 3, 3],
        color_map=[0xFFCC00], **kw),
}


@pytest.mark.parametrize("kind", list(VOXEL_KINDS))
@pytest.mark.parametrize("before, after", [(2.0, 0.5), (0.5, 2.0)])
def test_outlines_of_voxels_follow_the_model_matrix(kind, before, after):
    wanted = VOXEL_KINDS[kind](model_matrix=np.diag(np.float32([after] * 3 + [1])))
    fresh = shot(wanted)
    obj = VOXEL_KINDS[kind](model_matrix=np.diag(np.float32([before] * 3 + [1])))
    shot(obj)
    # the factory multiplies its bounds in, an assignment does not
    obj.model_matrix = wanted.model_matrix

    assert ink(fresh) > 500
    # a pixel on the edge of an outline may land either way
    assert differing(image(), fresh) <= 2


def test_an_area_light_keeps_its_aim():
    floor = k3d.mesh([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [0, 2, 3]],
                     color=0xFFFFFF, side="double")
    matrix = np.eye(4, dtype=np.float32)
    matrix[0, 3] = 0.7

    def light(intensity):
        return k3d.light("area", position=[0, 0, 1.2], target=[0, 0, 0], intensity=intensity,
                         width=0.6, height=0.6, model_matrix=matrix)

    fresh = shot(floor, light(6.0), lighting=0.2)
    obj = light(5.0)
    before = shot(floor, obj, lighting=0.2)
    obj.intensity = 6.0

    assert ink(fresh) > 1000
    assert differing(before, fresh, level=3) > 100
    assert differing(image(), fresh, level=1) == 0


BOXES = """
return Array.from(K3DInstance.getWorld().overlayDOMNode.children)
    .filter((node) => node.textContent.includes('boxed'))
    .map((node) => getComputedStyle(node).backgroundColor);
"""


@pytest.mark.parametrize("make", [
    lambda: k3d.label("boxed", [0, 0, 0], label_box=True),
    lambda: k3d.text("boxed", [0, 0, 0], label_box=True),
    lambda: k3d.text2d("boxed", [0.5, 0.5], label_box=True),
], ids=["label", "text", "text2d"])
def test_a_label_box_has_the_background_of_the_plot(make):
    shot(make())
    plot = pytest.plot
    plot.background_color = 0x102030
    image()

    assert js(BOXES) == ["rgb(16, 32, 48)"]


def test_the_leader_of_a_label_ends_at_its_text():
    """Whatever the matrix, both ends of the line project to where the label is anchored and drawn."""
    ends = []

    for position, matrix in (([0.4, 0.2, 0.1], np.eye(4)), ([0, 0, 0], MATRIX)):
        obj = k3d.label("leader", position, model_matrix=matrix.astype(np.float32), mode="side")
        shot(obj)
        ends.append(js("""
            const object = K3DInstance.getObjectById(arguments[0]);
            const {camera} = K3DInstance.getWorld();

            return [0, 3].map((o) => object.position.clone().fromArray(object.positions, o)
                .applyMatrix4(object.matrixWorld).project(camera).toArray());
        """, obj.id))

    np.testing.assert_allclose(ends[1], ends[0], atol=1e-3)
