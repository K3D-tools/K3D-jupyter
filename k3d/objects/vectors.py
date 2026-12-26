"""Vector objects for K3D."""

import numpy as np
from traitlets import Bool, List, TraitError, Unicode, validate

from ..helpers import Array, Float, Int, array_serialization_wrap, get_bounding_box, get_bounding_box_points
from .base import Drawable, TimeSeries, check_positions, resolve_color


class VectorField(Drawable):
    """
    A dense 3D or 2D vector field.

    By default, the origins of the vectors are assumed to be a grid inscribed in the -0.5 < x, y, z < 0.5 cube
    or -0.5 < x, y < 0.5 square, regardless of the passed vector field shape (aspect ratio etc.).
    Different grid size, shape and rotation can be obtained using the model_matrix.

    The color of the vectors is a gradient from origin_color to head_color. Heads, when used, have uniform head_color.

    For sparse (i.e. not forming a grid) 3D vectors, use the `Vectors` drawable.

    Attributes:
        vectors: `array_like`.
            Vector field of shape (L, H, W, 3) for 3D fields or (H, W, 2) for 2D fields.
        colors: `array_like`.
            Twice the length of vectors array of int: packed RGB colors
            (0xff0000 is red, 0xff is blue).
            The array has consecutive pairs (origin_color, head_color) for vectors in row-major order.
        origin_color: `int`.
            Packed RGB color of the origins (0xff0000 is red, 0xff is blue) when `colors` is empty.
        head_color: `int`.
            Packed RGB color of the vector heads (0xff0000 is red, 0xff is blue) when `colors` is empty.
        color: `int`.
            Packed RGB color of the vectors (0xff0000 is red, 0xff is blue), used for whichever of
            `origin_color` and `head_color` is not given.
        use_head: `bool`.
            Whether vectors should display an arrow head.
        head_size: `float`.
            The size of the arrow heads.
        scale: `float`.
            Scale factor for the vector lengths, for artificially scaling the vectors in place.
        line_width: `float`.
            Width of the vector segments.
        model_matrix: `array_like`.
            4x4 model transform matrix.
    """

    type = Unicode(read_only=True).tag(sync=True)
    vectors = Array(dtype=np.float32).tag(
        sync=True, **array_serialization_wrap("vectors")
    )
    colors = Array(dtype=np.uint32).tag(sync=True, **array_serialization_wrap("colors"))
    origin_color = Int(min=0, max=0xFFFFFF).tag(sync=True)
    head_color = Int(min=0, max=0xFFFFFF).tag(sync=True)
    use_head = Bool().tag(sync=True)
    head_size = Float(min=1e-6, default_value=1.0).tag(sync=True)
    scale = Float().tag(sync=True)
    line_width = Float(min=1e-6, default_value=0.01).tag(sync=True)
    model_matrix = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("model_matrix")
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.set_trait("type", "VectorField")

    @validate("vectors")
    def _validate_vectors(self, proposal):
        shape = proposal["value"].shape
        if len(shape) not in (3, 4) or len(shape) != shape[-1] + 1:
            raise TraitError(
                f"Vector field has invalid shape: {shape}, "
                "expected (L, H, W, 3) for a 3D or (H, W, 2) for a 2D field"
            )
        return np.array(proposal["value"], np.float32)

    def get_bounding_box(self):
        vectors = self.vectors
        if vectors.size == 0:
            return get_bounding_box(self.model_matrix)

        if vectors.ndim == 3:
            height, width, _ = vectors.shape
            length = 1
            origins = (
                np.arange(width).reshape(1, width) / width - 0.5,
                np.arange(height).reshape(height, 1) / height - 0.5,
            )
        else:
            length, height, width, _ = vectors.shape
            origins = (
                np.arange(width).reshape(1, 1, width) / width - 0.5,
                np.arange(height).reshape(1, height, 1) / height - 0.5,
                np.arange(length).reshape(length, 1, 1) / length - 0.5,
            )

        # Match the grid and arrow length used by the browser's VectorField renderer.
        scalar = (self.scale or 1.0) / max(width, height, length) / 2.0
        bounds = []
        for axis, origin in enumerate(origins):
            tip = origin + vectors[..., axis] * scalar
            bounds.extend([min(float(np.min(origin)), float(np.nanmin(tip))),
                           max(float(np.max(origin)), float(np.nanmax(tip)))])
        if vectors.ndim == 3:
            bounds.extend([0.0, 0.0])

        return get_bounding_box(self.model_matrix, bounds)


class Vectors(Drawable):
    """
    3D vectors.

    The color of the vectors is a gradient from origin_color to head_color. Heads, when used, have uniform head_color.

    For dense (i.e. forming a grid) 3D or 2D vectors, use the `VectorField` drawable.

    Attributes:
        vectors: `array_like`.
            The vectors as (dx, dy, dz) float triples.
        origins: `array_like`.
            Same-size array of (x, y, z) coordinates of vector origins.
        colors: `array_like`.
            Twice the length of vectors array of int: packed RGB colors
            (0xff0000 is red, 0xff is blue).
            The array has consecutive pairs (origin_color, head_color) for vectors in row-major order.
        origin_color: `int`.
            Packed RGB color of the origins (0xff0000 is red, 0xff is blue), default: same as color.
        head_color: `int`.
            Packed RGB color of the vector heads (0xff0000 is red, 0xff is blue), default: same as color.
        color: `int`.
            Packed RGB color of the vectors (0xff0000 is red, 0xff is blue), used for whichever of
            `origin_color` and `head_color` is not given.
        use_head: `bool`.
            Whether vectors should display an arrow head.
        head_size: `float`.
            The size of the arrow heads.
        labels: `list` of `str`.
            Captions to display next to the vectors.
        label_size: `float`.
            Label font size in 'em' HTML units.
        line_width: `float`.
            Width of the vector segments.
        model_matrix: `array_like`.
            4x4 model transform matrix.
    """

    type = Unicode(read_only=True).tag(sync=True)
    origins = Array(dtype=np.float32).tag(
        sync=True, **array_serialization_wrap("origins")
    )
    vectors = Array(dtype=np.float32).tag(
        sync=True, **array_serialization_wrap("vectors")
    )
    colors = Array(dtype=np.uint32).tag(sync=True, **array_serialization_wrap("colors"))
    origin_color = Int(min=0, max=0xFFFFFF).tag(sync=True)
    head_color = Int(min=0, max=0xFFFFFF).tag(sync=True)
    use_head = Bool().tag(sync=True)
    head_size = Float(min=1e-6, default_value=1.0).tag(sync=True)
    labels = List(default_value=[]).tag(sync=True)
    label_size = Float(min=1e-6, default_value=1.0).tag(sync=True)
    line_width = Float(min=1e-6, default_value=0.01).tag(sync=True)
    model_matrix = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("model_matrix")
    )

    def __init__(self, **kwargs):
        sources = ("colors",)
        left_out = [resolve_color(kwargs, sources, name) for name in ("origin_color", "head_color")]

        super().__init__(**kwargs)

        self._follow_color_sources(left_out, sources)

        self.set_trait("type", "Vectors")

    @validate("origins", "vectors")
    def _validate_ends(self, proposal):
        return check_positions(proposal["trait"].name, proposal["value"])

    def get_bounding_box(self):
        # the box holds both ends of every arrow; the components alone are not positions
        origins, vectors = self.origins, self.vectors

        if isinstance(origins, dict) or isinstance(vectors, dict):
            frames = origins if isinstance(origins, dict) else vectors
            ends = {}

            for key in frames:
                o = origins[key] if isinstance(origins, dict) else origins
                v = vectors[key] if isinstance(vectors, dict) else vectors
                ends[key] = np.concatenate([np.asarray(o).reshape(-1, 3),
                                            np.asarray(o).reshape(-1, 3) + np.asarray(v).reshape(-1, 3)])

            return get_bounding_box_points(ends, self.model_matrix)

        origins = np.asarray(origins).reshape(-1, 3)
        vectors = np.asarray(vectors).reshape(-1, 3)

        return get_bounding_box_points(np.concatenate([origins, origins + vectors]), self.model_matrix)
