import os

import numpy as np
import SimpleITK as sitk

import k3d

# a low budget for a page that traces in the reader's browser; the denoiser is what makes it
# presentable. The still in the gallery is rendered with the same budget.
SAMPLES = 32
BOUNCES = 5

# the framing Artur settled on, read off the plot with the camera he orbited to
CAMERA = [82.32, -141.33, 74.31, -3.12, 5.48, -7.39, 0.03, 0.17, 0.99]
FOCUS_DISTANCE = 131.2


def generate():
    filepath = os.path.join(os.path.abspath(os.path.dirname(__file__)),
                            '../../../reference/assets/factory/heart.mhd')

    im_sitk = sitk.ReadImage(filepath)
    img = sitk.GetArrayFromImage(im_sitk)
    size = np.array(im_sitk.GetSize()) * np.array(im_sitk.GetSpacing())

    # OrRd_r with its colour channels lifted above 1: the transfer function is what the medium
    # emits and reflects, so values over unity are a brighter tissue, not a clipped one
    color_map = (np.array(k3d.colormaps.matplotlib_color_maps.OrRd_r).reshape(-1, 4)
                 * np.array([1, 1.25, 1.25, 1.25])).astype(np.float32)

    plt_volume = k3d.volume(img.astype(np.float16),
                            alpha_coef=250,
                            samples=256,
                            # 3.3.0's tracer no longer loses the light of paths that escape to
                            # the dark backdrop; 2.25 was set against that loss and burns the
                            # tissue to yellow now. 1.4 gives back the 3.2.0 exposure (mean level
                            # 64 against 66, 2% of pixels clipped against 3%).
                            light_scale=1.4,
                            color_range=[300, 900],
                            color_map=color_map,
                            compression_level=5)

    plt_volume.transform.bounds = [-size[0] / 2, size[0] / 2,
                                   -size[1] / 2, size[1] / 2,
                                   -size[2] / 2, size[2] / 2]

    plot = k3d.plot(renderer='cinematic',
                    environment='neutral',
                    background_color=0x2A2C30,
                    grid_visible=False,
                    camera_auto_fit=False,
                    colorbar_object_id=0,
                    axes_helper=0,
                    screenshot_scale=1,
                    cinematic_samples=SAMPLES,
                    cinematic_bounces=BOUNCES,
                    cinematic_denoise=1.0,
                    cinematic_bokeh_size=10.0,
                    lighting=1.5)
    plot += plt_volume

    plot.cinematic_focus_distance = FOCUS_DISTANCE
    plot.camera = CAMERA

    plot.snapshot_type = 'inline'
    return plot.get_snapshot()
