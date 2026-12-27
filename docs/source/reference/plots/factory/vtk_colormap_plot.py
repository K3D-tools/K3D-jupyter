import os

import pyvista as pv

import k3d
from k3d.colormaps import matplotlib_color_maps


def generate():
    filepath = os.path.join(os.path.abspath(os.path.dirname(__file__)),
                            '../../assets/factory/bunny.vtp')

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

    plot = k3d.plot()
    plot += plt_vtk

    plot.snapshot_type = 'inline'
    return plot.get_snapshot()
