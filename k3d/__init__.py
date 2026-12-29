"""K3D-jupyter: 3D plots for Jupyter and for stand-alone HTML files.

Documentation: https://k3d-jupyter.org
For language models and coding agents: https://k3d-jupyter.org/llms.txt is the index, and
https://k3d-jupyter.org/user/agents.md lists what differs from other plotting libraries.
"""
from . import platonic
from ._protocol import switch_to_binary_protocol, switch_to_text_protocol
from ._version import __version__
from .colormaps import basic_color_maps, matplotlib_color_maps, paraview_color_maps
from .factory import (
                        _default_color,
                        default_colormap,
                        glb,
                        gltf,
                        label,
                        light,
                        line,
                        lines,
                        marching_cubes,
                        mesh,
                        mip,
                        nice_colors,
                        plot,
                        points,
                        sparse_voxels,
                        stl,
                        surface,
                        text,
                        text2d,
                        texture,
                        texture_text,
                        vector_field,
                        vectors,
                        volume,
                        volume_slice,
                        voxel_chunk,
                        voxels,
                        voxels_group,
                        vtk_poly_data,
)
from .objects import clone_object, create_object
from .plot import Plot
from .transfer_function_editor import transfer_function_editor
from .transform import transform

__all__ = [
    "Plot",
    "__version__",
    "_default_color",
    "basic_color_maps",
    "clone_object",
    "create_object",
    "default_colormap",
    "glb",
    "gltf",
    "label",
    "light",
    "line",
    "lines",
    "marching_cubes",
    "matplotlib_color_maps",
    "mesh",
    "mip",
    "nice_colors",
    "paraview_color_maps",
    "platonic",
    "plot",
    "points",
    "sparse_voxels",
    "stl",
    "surface",
    "switch_to_binary_protocol",
    "switch_to_text_protocol",
    "text",
    "text2d",
    "texture",
    "texture_text",
    "transfer_function_editor",
    "transform",
    "vector_field",
    "vectors",
    "volume",
    "volume_slice",
    "voxel_chunk",
    "voxels",
    "voxels_group",
    "vtk_poly_data",
]
