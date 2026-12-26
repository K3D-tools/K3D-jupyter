"""Alpha of opaque textures under peeling, the turn of the environment, strips, textures left behind."""
import io

import numpy as np
import pytest
from PIL import Image

import k3d

from .live_edit import differing, image, ink, js, shot

QUAD = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1], [-1, 0, 1]], np.float32)
UVS = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], np.float32)
WALL = QUAD + np.float32([0, 0.5, 0])


def png(color):
    out = io.BytesIO()
    Image.fromarray(np.full((8, 8, len(color)), color, np.uint8)).save(out, "PNG")

    return out.getvalue()


def quad(vertices=QUAD, **kwargs):
    return k3d.mesh(vertices, [[0, 1, 2], [0, 2, 3]], side="double", **kwargs)


def seen_from(camera, *objects, **traits):
    shot(*objects, **traits)
    pytest.plot.camera = camera

    return image()


def textured(kind):
    if kind == "texture":
        return k3d.texture(binary=png([255, 0, 0, 60]), file_format="png",
                           model_matrix=[[2, 0, 0, 0], [0, 0, 1, 0], [0, 2, 0, 0], [0, 0, 0, 1]])

    return quad(texture=png([255, 0, 0, 160]), texture_file_format="png", uvs=UVS, alpha_mode=kind)


@pytest.mark.parametrize("kind", ["opaque", "mask", "texture"])
def test_an_opaque_texture_stays_opaque_under_peeling(kind):
    expected = shot(textured(kind), quad(WALL, color=0x0000FF))
    peeled = shot(textured(kind), quad(WALL, color=0x0000FF), depth_peels=4)

    assert ink(expected) > 1000
    assert differing(peeled, expected, level=30) < 200


def test_opacity_set_live_under_peeling_is_that_of_a_fresh_plot():
    obj, wall = quad(color=0xFF0000), quad(WALL, color=0x0000FF)
    shot(obj, wall, depth_peels=4)

    for opacity in (0.4, 1.0):
        obj.opacity = opacity
        live = image()
        expected = shot(quad(color=0xFF0000, opacity=opacity), quad(WALL, color=0x0000FF), depth_peels=4)
        assert differing(live, expected) < 50
        obj = pytest.plot.objects[0]


@pytest.mark.parametrize("trait", ["emissive_map", "normal_map", "metalness_roughness_map", "occlusion_map"])
def test_a_replaced_image_map_is_freed(trait):
    def maps(value):
        return {trait: png([value, 90, 200])}

    obj = quad(uvs=UVS, attribute=[0, 1, 0, 1], color_map=k3d.matplotlib_color_maps.Jet, color_range=[0, 1],
               **maps(10))
    shot(obj)
    count = "return K3DInstance.getWorld().renderer.info.memory.textures"
    before = js(count)

    for value in range(20, 80, 10):
        setattr(obj, trait, maps(value)[trait])
        image()

    assert js(count) <= before + 1


def test_the_environment_turns_as_the_light_of_points_does():
    """The only up axis with a turn about y."""
    env = np.full((64, 128, 3), 0.05, np.float32)
    env[22:34, 20:36] = 6
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 49), np.linspace(0, np.pi, 25))
    ball = np.stack([np.sin(v) * np.cos(u), np.sin(v) * np.sin(u), np.cos(v)], -1).reshape(-1, 3)
    corner = (np.arange(24)[:, None] * 49 + np.arange(48)).ravel()
    faces = np.concatenate([np.stack([corner, corner + 49, corner + 50], 1),
                            np.stack([corner, corner + 50, corner + 1], 1)])
    params = {"renderer": "advanced", "ao_strength": 0.0, "environment": env, "camera_up_axis": "y",
              "environment_rotation": 1.0}

    def bright(obj, camera):
        return seen_from([*camera, 0, 0, 0, 0, 1, 0], obj, **params).astype(float).mean()

    views = [(3, 0, 0.01), (-3, 0, 0.01), (0.01, 0, 3), (0.01, 0, -3)]
    mesh = [bright(k3d.mesh(ball, faces, normals=ball, flat_shading=False, color=0x888888, roughness=1.0,
                            side="double"), c) for c in views]
    points = [bright(k3d.points([[0, 0, 0]], point_size=2.0, shader="3d", color=0x888888), c) for c in views]

    assert np.corrcoef(mesh, points)[0, 1] > 0.8


def test_a_label_added_while_rendering_in_strips_is_shown():
    def scene():
        return [quad(), k3d.text2d("k3d", position=[0.1, 0.1]), k3d.label("here", [0.3, 0.3, 0.9], size=2.0)]

    shot(*scene())
    shot(*scene(), rendering_steps=2)
    hidden = js("""return K3DInstance.getWorld().K3DObjects.children.filter((c) => c.domElements)
        .map((c) => c.domElements[0].style.display)""")

    assert hidden and "none" not in hidden


def test_a_screenshot_of_any_scale_is_drawn_or_refused():
    shot(quad())
    size = js("""return K3DInstance.getScreenshot(0.0001, true).then((c) => [c.width, c.height])""")
    assert size == [1, 1]

    answer = js("""return K3DInstance.getScreenshot(1 + K3DInstance.gpuInfo.maxTextureSize
        / K3DInstance.getWorld().width, true).then(() => 'drawn', (e) => e.message)""")
    assert "screenshot_scale" in answer
