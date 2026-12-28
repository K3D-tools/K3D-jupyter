"""A screenshot at another scale, shape or format shows the plot it was taken of."""
import io

import numpy as np
import pytest
from PIL import Image

import k3d
from k3d.headless import get_headless_driver, k3d_remote

FIELD = np.linspace(0, 1, 6 ** 3, dtype=np.float32).reshape(6, 6, 6)


def session(width, height, **parameters):
    plot = k3d.plot(grid_visible=False, axes_helper=0, menu_visibility=False, **parameters)

    return k3d_remote(plot, get_headless_driver(), width=width, height=height, port=0)


def picture(remote, **arguments):
    remote.sync(hold_until_refreshed=True)

    return np.asarray(Image.open(io.BytesIO(remote.get_screenshot(**arguments))).convert("RGBA")).astype(int)


def centre(image, channel):
    """Where the ink of one colour sits, as fractions of the image."""
    others = [c for c in range(3) if c != channel]
    ys, xs = np.where((image[..., channel] > 150) & (image[..., others].max(axis=2) < 90))
    assert len(xs) > 0, "the text is not in the picture"

    return xs.mean() / image.shape[1], ys.mean() / image.shape[0]


@pytest.mark.parametrize("scale", [0.5, 2.0])
def test_texts_stay_in_place_at_every_screenshot_scale(scale):
    places = {}

    for s in (1.0, scale):
        remote = session(400, 300, screenshot_scale=s, camera_auto_fit=False)
        remote.k3d_plot += k3d.text2d("AAA", position=[0, 0], color=0xff0000, size=1.5, label_box=False)
        remote.k3d_plot += k3d.text2d("BBB", position=[0.5, 0.5], color=0x00ff00, size=1.5, label_box=False,
                                      reference_point="cc")
        remote.k3d_plot += k3d.text2d("CCC", position=[1, 1], color=0x0000ff, size=1.5, label_box=False,
                                      reference_point="rb")
        image = picture(remote, only_canvas=False)
        remote.close()
        assert image.shape[:2] == (int(300 * s), int(400 * s))
        places[s] = [centre(image, channel) for channel in range(3)]

    assert np.abs(np.array(places[1.0]) - np.array(places[scale])).max() < 0.02


def test_auto_fit_keeps_the_scene_inside_a_portrait_plot():
    remote = session(200, 800, camera_auto_fit=True, screenshot_scale=1)
    remote.sync(hold_until_refreshed=True)
    remote.k3d_plot += k3d.voxels(np.ones((2, 2, 2), np.uint8), bounds=[-1, 1, -1, 1, -1, 1], outlines=False)
    image = picture(remote)[..., :3]
    remote.close()
    ink = np.abs(image - image[0, 0]).max(axis=2) > 30

    assert ink.any()
    assert not (ink[:, 0].any() or ink[:, -1].any()), "the scene is cut at the sides"


def test_a_jpeg_of_a_transparent_plot_is_on_white():
    remote = session(120, 90, background_color=-1, screenshot_scale=1, camera_auto_fit=False)
    image = picture(remote, format="jpeg")
    remote.close()

    assert image[0, 0, :3].min() > 240


def test_depth_peels_set_along_with_the_slice_leave_volume_sides_drawing():
    remote = session(400, 300, camera_mode="volume_sides", screenshot_scale=1, antialias=2)
    remote.sync(hold_until_refreshed=True)
    section = k3d.volume_slice(FIELD, slice_z=3, color_range=[0, 1])
    remote.k3d_plot += section
    remote.k3d_plot.slice_viewer_object_id = section.id
    # in the same sync: the controls still hold the object the peels rebuild
    remote.k3d_plot.depth_peels = 4
    image = picture(remote)
    remote.close()

    assert (np.abs(image - image[0, 0]).max(axis=2) > 30).any()
