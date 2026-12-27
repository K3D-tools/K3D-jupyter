import os

import pyvista as pv

import k3d
from k3d.colormaps import matplotlib_color_maps
from k3d.headless import get_headless_driver, k3d_remote


def generate():
    filepath = os.path.join(os.path.abspath(os.path.dirname(__file__)),
                            '../../../reference/assets/factory/bunny.vtp')

    data = pv.read(filepath)
    # a color map takes one number per point
    data['normal_z'] = data['Normals'][:, 2]

    plt_vtk = k3d.vtk_poly_data(data,
                                color_attribute=('normal_z', -1, 1),
                                color_map=matplotlib_color_maps.Rainbow,
                                model_matrix=(1.0, 0.0, 0.0, 0.0,
                                              0.0, 0.0, 1.0, 0.0,
                                              0.0, 1.0, 0.0, 0.0,
                                              0.0, 0.0, 0.0, 1.0))

    plot = k3d.plot(screenshot_scale=1,
                    grid_visible=False,
                    axes_helper=0)
    plot += plt_vtk

    headless = k3d_remote(plot, get_headless_driver(), width=800, height=800)

    headless.sync(hold_until_refreshed=True)
    headless.camera_reset(1)

    screenshot = headless.get_screenshot()
    headless.close()

    return screenshot
