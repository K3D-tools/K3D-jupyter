"""Points objects for K3D."""

import numpy as np
from traitlets import TraitError, Unicode, validate

from ..helpers import (
    Array,
    Float,
    Int,
    _flatten_frames,
    array_serialization_wrap,
    get_bounding_box_points,
    minmax,
)
from .base import EPSILON, DrawableWithCallback, ListOrArray, TimeSeries, has_data, resolve_color


class Points(DrawableWithCallback):
    """
    A point cloud.

    Attributes:
        positions: `array_like`.
            Array with (x, y, z) coordinates of the points.
        colors: `array_like`.
            Same-length array of (`int`) packed RGB color of the points (0xff0000 is red, 0xff is blue).
        color: `int`.
            Packed RGB color of the points (0xff0000 is red, 0xff is blue). It multiplies `colors`
            and the colormap; left out, it is white when either is given.
        point_size: `float`.
            Diameter of the balls representing the points in 3D space.
        point_sizes: `array_like`.
            Same-length array of `float` sizes of the points.
        shader: `str`.
            Display style (name of the shader used) of the points.
            Legal values are:

            :`flat`: simple circles with uniform color,

            :`dot`: simple dot with uniform color,

            :`3d`: little 3D balls (impostors) with full PBR lighting - the highlights
                are driven by `roughness` and `metalness` (`3dSpecular` is accepted
                as a legacy alias),

            :`mesh`: high precision triangle mesh of a ball (high quality and GPU load).
        roughness: `float`.
            Roughness of object material.
        metalness: `float`.
            Metalness of object material.
        mesh_detail: `int`.
            Default is 2. Setting this to a value greater than 0 adds more vertices making it no longer an
            icosahedron. When detail is greater than 1, it's effectively a sphere. Only valid if shader='mesh'
        opacity: `float`.
            Opacity of the points, in the range 0.0 to 1.0.
        opacities: `array_like`.
            Same-length array of `float` opacities of the points, used instead of `opacity`.
        attribute: `array_like`.
            Array of float attribute for the color mapping, coresponding to each point.
        color_map: `list`.
            A list of float quadruplets (attribute value, R, G, B), sorted by attribute value. The first
            quadruplet should have value 0.0, the last 1.0; R, G, B are RGB color components in the range 0.0 to 1.0.
        color_range: `list`.
            A pair [min_value, max_value], which determines the levels of color attribute mapped
            to 0 and 1 in the color map respectively.
        opacity_function: `array`.
            A list of float tuples (attribute value, opacity), sorted by attribute value. The first
            tuples should have value 0.0, the last 1.0; opacity is in the range 0.0 to 1.0.
        model_matrix: `array_like`.
            4x4 model transform matrix.
    """

    type = Unicode(read_only=True).tag(sync=True)
    positions = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("positions")
    )
    colors = TimeSeries(Array(dtype=np.uint32)).tag(
        sync=True, **array_serialization_wrap("colors")
    )
    color = TimeSeries(Int(min=0, max=0xFFFFFF)).tag(sync=True)
    point_size = TimeSeries(Float(min=EPSILON, default_value=1.0)).tag(sync=True)
    point_sizes = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("point_sizes")
    )
    opacity = TimeSeries(Float(min=0.0, max=1.0, default_value=1.0)).tag(sync=True)
    opacities = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("opacities")
    )
    shader = TimeSeries(Unicode()).tag(sync=True)
    roughness = TimeSeries(Float(default_value=0.4, min=0.0, max=1.0)).tag(sync=True)
    metalness = TimeSeries(Float(default_value=0.0, min=0.0, max=1.0)).tag(sync=True)
    mesh_detail = TimeSeries(Int(min=0, max=12)).tag(sync=True)
    attribute = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("attribute")
    )
    color_map = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("color_map")
    )
    color_range = TimeSeries(ListOrArray(minlen=2, maxlen=2, empty_ok=True)).tag(
        sync=True
    )
    opacity_function = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("opacity_function")
    )
    model_matrix = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("model_matrix")
    )

    _color_range_sources = ("attribute",)

    def __init__(self, **kwargs):
        sources = ("colors", "attribute")
        left_out = [resolve_color(kwargs, sources)]

        super().__init__(**kwargs)

        self._follow_color_sources(left_out, sources)

        self.set_trait("type", "Points")

    @validate("positions")
    def _validate_positions(self, proposal):
        shape = proposal["value"].shape
        if (len(shape) > 1 and shape[-1] != 3 and proposal["value"].size) or proposal["value"].size % 3:
            raise TraitError("positions has wrong shape: %s ((n, 3) required)" % (shape,))
        return proposal["value"]

    @validate("colors")
    def _validate_colors(self, proposal):
        if type(self.positions) is dict:
            return proposal["value"]

        required = self.positions.size // 3  # (x, y, z) triplet per 1 color
        actual = proposal["value"].size
        if actual != 0 and required != actual:
            raise TraitError(
                "colors has wrong size: %s (%s required, one per point)" % (actual, required)
            )
        return proposal["value"]

    def get_bounding_box(self):
        sizes = self.point_sizes if has_data(self.point_sizes) else self.point_size
        # a dot is measured in pixels, the others take room in the scene
        radius = 0.0 if self.shader == "dot" else 0.5 * minmax(_flatten_frames(sizes))[1]

        return get_bounding_box_points(self.positions, self.model_matrix, radius)
