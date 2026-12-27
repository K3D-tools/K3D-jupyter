"""Volumetric objects for K3D."""

import warnings

import numpy as np
from traitlets import Bool, HasTraits, List, TraitError, Unicode, observe, validate

from ..helpers import (
    Array,
    Float,
    Int,
    array_serialization_wrap,
    get_bounding_box,
    nested_volume,
    shape_validation,
    sparse_voxels_validation,
)
from .base import (
    Drawable,
    DrawableWithCallback,
    DrawableWithVoxelCallback,
    ListOrArray,
    ListOrSingle,
    TimeSeries,
    volume_dtype,
)


class ChunkedVolume(HasTraits):
    """A volume given as chunks of a mostly empty space instead of one dense array."""

    chunks = List(default_value=[]).tag(sync=True, **array_serialization_wrap("chunks"))
    space_size = Array(dtype=np.uint32).tag(
        sync=True, **array_serialization_wrap("space_size")
    )
    fill_value = Float(default_value=0.0).tag(sync=True)

    @validate("chunks")
    def _validate_chunks(self, proposal):
        chunks = proposal["value"]

        if chunks:
            size = np.max([np.shape(chunk["data"])[::-1] for chunk in chunks], axis=0)

            if any(np.any(np.asarray(chunk["coord"]) % size) for chunk in chunks):
                warnings.warn(
                    "the coord of a chunk has to be a multiple of the size of a chunk, here %s: "
                    "one that is not is drawn at the nearest multiple below" % size.tolist(),
                    stacklevel=2,
                )

        return chunks

    @observe("volume", "scalar_field")
    def _dense_replaces_chunks(self, change):
        # chunks come before the dense array: left there, the new one would never be drawn
        if self.chunks and (isinstance(change["new"], dict) or np.size(change["new"]) > 0):
            self.chunks = []


class MarchingCubes(ChunkedVolume, DrawableWithCallback):
    """
    An isosurface in a scalar field obtained through Marching Cubes algorithm.

    The default domain of the scalar field is -0.5 < x, y, z < 0.5.
    If the domain should be different, the bounding box needs to be transformed using the model_matrix.

    Attributes:
        scalar_field: `array_like`.
            A 3D scalar field of values, indexed as [z, y, x].
        chunks: `list`.
            The field as chunks of a mostly empty space instead of scalar_field: dicts
            {data: 3D array indexed [z, y, x], coord: [x, y, z] of its first voxel}.
        space_size: `array_like`.
            Size [x, y, z] in voxels of the space the chunks lie in.
        fill_value: `float`.
            Value of the field wherever no chunk is, and in place of every NaN.
        level: `float`.
            Value at the computed isosurface.
        spacings_x: `array_like`.
            Distances between consecutive samples along x: one shorter than that axis of
            scalar_field. Any other length is ignored and the axis falls back to even spacing.
        spacings_y: `array_like`.
            Distances between consecutive samples along y, one shorter than that axis.
        spacings_z: `array_like`.
            Distances between consecutive samples along z, one shorter than that axis.
        color: `int`.
            Packed RGB color of the isosurface (0xff0000 is red, 0xff is blue).
        attribute: `array_like`.
            3D array of float sampled on the same grid as scalar_field, from which the surface
            colour is read at each vertex. A flat, per-vertex array is not accepted: it cannot be
            sampled at a position and is ignored, with a warning in the browser console.
        color_map: `list`.
            A list of float quadruplets (attribute value, R, G, B), sorted by attribute value. The first
            quadruplet should have value 0.0, the last 1.0; R, G, B are RGB color components in the range 0.0 to 1.0.
        color_range: `list`.
            A pair [min_value, max_value], which determines the levels of color attribute mapped
            to 0 and 1 in the color map respectively.
        opacity_function: `array`.
            A list of float tuples (attribute value, opacity), sorted by attribute value. The first
            tuples should have value 0.0, the last 1.0; opacity is in the range 0.0 to 1.0.
        wireframe: `bool`.
            Whether mesh should display as wireframe.
        flat_shading: `bool`.
            Whether mesh should display with flat shading.
        roughness: `float`.
            Roughness of object material.
        metalness: `float`.
            Metalness of object material.
        opacity: `float`.
            Opacity of mesh.
        model_matrix: `array_like`.
            4x4 model transform matrix.
    """

    type = Unicode(read_only=True).tag(sync=True)
    scalar_field = Array(dtype=np.float32).tag(
        sync=True, **array_serialization_wrap("scalar_field")
    )
    spacings_x = Array(dtype=np.float32).tag(
        sync=True, **array_serialization_wrap("spacings_x")
    )
    spacings_y = Array(dtype=np.float32).tag(
        sync=True, **array_serialization_wrap("spacings_y")
    )
    spacings_z = Array(dtype=np.float32).tag(
        sync=True, **array_serialization_wrap("spacings_z")
    )
    level = Float().tag(sync=True)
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
    color = Int(min=0, max=0xFFFFFF).tag(sync=True)
    wireframe = Bool().tag(sync=True)
    flat_shading = Bool().tag(sync=True)
    roughness = TimeSeries(Float(default_value=0.4, min=0.0, max=1.0)).tag(sync=True)
    metalness = TimeSeries(Float(default_value=0.0, min=0.0, max=1.0)).tag(sync=True)
    opacity = TimeSeries(Float(min=0.0, max=1.0, default_value=1.0)).tag(sync=True)
    model_matrix = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("model_matrix")
    )

    @validate("scalar_field")
    def _validate_scalar_field(self, proposal):
        if proposal["value"].size and proposal["value"].ndim != 3:
            raise TraitError("scalar_field needs three axes, not the shape %s" % (proposal["value"].shape,))
        return proposal["value"]

    def get_bounding_box(self):
        return get_bounding_box(self.model_matrix)

    _color_range_sources = ("attribute",)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.set_trait("type", "MarchingCubes")


def _channels(volumes):
    """Hold a multi-channel slice to what the browser's colormap can build a gradient for."""
    if len(volumes) > 2:
        raise TraitError(
            "volume_slice takes one or two channels, got %d: the browser builds the colormap "
            "gradient for one or two and raises on more" % len(volumes)
        )

    return volumes


class VolumeSlice(ChunkedVolume, DrawableWithCallback):
    """Create a Volume slice drawable.

    Arguments:
        volume: `array_like`.
            3D array of `float`, indexed as [z, y, x].
        chunks: `list`.
            The volume as chunks of a mostly empty space instead of volume: dicts
            {data: 3D array indexed [z, y, x], coord: [x, y, z] of its first voxel}.
        space_size: `array_like`.
            Size [x, y, z] in voxels of the space the chunks lie in.
        fill_value: `float`.
            Value read wherever no chunk is, and in place of every NaN.
        color_map: `list`.
            A list of float quadruplets (attribute value, R, G, B), sorted by attribute value. The first
            quadruplet should have value 0.0, the last 1.0; R, G, B are RGB color components in the range 0.0 to 1.0.
        color_range: `list`.
            A pair [min_value, max_value], which determines the levels of color attribute mapped
            to 0 and 1 in the color map respectively.
        opacity_function: `array`.
            A list of float tuples (attribute value, opacity), sorted by attribute value. The first
            typles should have value 0.0, the last 1.0; opacity is in the range 0.0 to 1.0.
        opacity: `float`.
            Opacity of slice.
        slice_x: `int`.
            Number of slice. -1 for hidden.
        slice_y: `int`.
            Number of slice. -1 for hidden.
        slice_z: `int`.
            Number of slice. -1 for hidden.
        interpolation: `int`.
            0 - no interpolation, 1 - linear, 2 - cubic.
        mask: `array_like`.
            3D array of `int` in range (0, 255), indexed as [z, y, x].
        active_masks: `array_like`.
            List of values from mask.
        color_map_masks: `list`.
            Flat array of `int` packed RGB colors (0xff0000 is red, 0xff is blue).
            Unlike the color_map of voxels, the color at index i is for mask value i, so the
            first one belongs to 0.
        mask_opacity: `Float`.
            Mask enhanced coefficient.
        name: `string`.
            A name of a object
        kwargs: `dict`.
            Dictionary arguments to configure transform and model_matrix.
        model_matrix: `array_like`.
            4x4 model transform matrix."""

    type = Unicode(read_only=True).tag(sync=True)
    # ListOrSingle, not Array: a list of arrays is a multi-channel slice, and the browser keys
    # the shader's TEXTURE_COUNT off its length. A bare Array() coerces the list into one 4D
    # array, which then renders as a single channel with a mangled shape.
    volume = TimeSeries(ListOrSingle(Array())).tag(
        sync=True, **array_serialization_wrap("volume")
    )
    color_map = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("color_map")
    )
    # deliberately no maxlen: a multi-channel slice carries two bounds per channel
    color_range = TimeSeries(ListOrArray(minlen=2, empty_ok=True)).tag(sync=True)
    opacity_function = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("opacity_function")
    )
    opacity = TimeSeries(Float(min=0.0, max=1.0, default_value=1.0)).tag(sync=True)
    slice_x = TimeSeries(Int()).tag(sync=True)
    slice_y = TimeSeries(Int()).tag(sync=True)
    slice_z = TimeSeries(Int()).tag(sync=True)
    interpolation = TimeSeries(Int()).tag(sync=True)
    mask = Array(dtype=np.uint8).tag(sync=True, **array_serialization_wrap("mask"))
    active_masks = Array(dtype=np.uint8).tag(
        sync=True, **array_serialization_wrap("active_masks")
    )
    color_map_masks = Array(dtype=np.uint32).tag(
        sync=True, **array_serialization_wrap("color_map_masks")
    )
    mask_opacity = TimeSeries(Float(min=0.0, max=1.0)).tag(sync=True)
    model_matrix = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("model_matrix")
    )

    _color_range_sources = ("volume",)
    _color_range_channels = True

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.set_trait("type", "VolumeSlice")

    @validate("volume")
    def _validate_volume(self, proposal):
        value = nested_volume(proposal["value"])

        # one entry per channel, each held to the same dtype rule as a single volume
        if type(value) is list:
            return [volume_dtype(channel) for channel in _channels(value)]

        if type(value) is np.ndarray and value.dtype is np.dtype(object):
            return [volume_dtype(channel) for channel in _channels(value.tolist())]

        return volume_dtype(value)

    def get_bounding_box(self):
        return get_bounding_box(self.model_matrix)


class Volume(ChunkedVolume, Drawable):
    """
    3D volumetric data.

    By default, the volume are a grid inscribed in the -0.5 < x, y, z < 0.5 cube
    regardless of the passed voxel array shape (aspect ratio etc.).

    Attributes:
        volume: `array_like`.
            3D array of `float`, indexed as [z, y, x].
        color_map: `array_like`.
            A list of float quadruplets (attribute value, R, G, B), sorted by attribute value. The first
            quadruplet should have value 0.0, the last 1.0; R, G, B are RGB color components in the range 0.0 to 1.0.
        opacity_function: `array`.
            A list of float tuples (attribute value, opacity), sorted by attribute value. The first
            typles should have value 0.0, the last 1.0; opacity is in the range 0.0 to 1.0.
        color_range: `list`.
            A pair [min_value, max_value], which determines the levels of color attribute mapped
            to 0 and 1 in the color map respectively.
        samples: `float`.
            Number of iteration per 1 unit of space.
        alpha_coef: `float`.
            Alpha multiplier.
        gradient_step: `float`.
            Distance the finite differences of the shading gradient are taken over, as a fraction
            of the mean edge of the volume's box.
        roughness: `float`.
            Roughness of the specular highlight of the isodensity surface (GGX), 0.0-1.0.
        metalness: `float`.
            Metalness of the specular highlight: 0.0 dielectric, 1.0 metal tinted
            by the transfer-function colour.
        light_scale: `float`.
            Multiplies the light the medium collects, so the volume can be exposed without
            touching the rest of the scene. Only the cinematic renderer reads it. Every
            ratio in the image survives, self-shadowing included - unlike a brighter
            environment, which lifts the geometry around the volume as well.
        scattering_anisotropy: `float`.
            Henyey-Greenstein asymmetry of the light the medium scatters, -0.95 to 0.95.
            0 scatters evenly in every direction; toward 1 the light carries on mostly the
            way it was going, so a beam in thin fog glows seen against its lamp and fades
            seen from the side; below 0 it scatters back. Only the cinematic renderer
            reads it.
        shadow: `str`.
            Type of shadow on volume.

            Legal values are:

            :`off`: shadow disabled,

            :`on_demand`: update shadow map on demand ( self.shadow_map_update() ),

            :`dynamic`: update shadow map automaticaly every shadow_delay.
        shadow_delay: `float`.
            Minimum number of miliseconds between shadow map updates.
        shadow_res: `int`.
            Resolution of shadow map.
        interpolation: `bool`.
            Whether volume raycasting should interpolate data or not.
        mask: `array_like`.
            3D array of `int` in range (0, 255), indexed as [z, y, x].
        mask_opacities: `array_like`.
            List of opacity values for mask.
        model_matrix: `array_like`.
            4x4 model transform matrix.
    """

    type = Unicode(read_only=True).tag(sync=True)
    volume = TimeSeries(Array()).tag(sync=True, **array_serialization_wrap("volume"))
    color_map = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("color_map")
    )
    opacity_function = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("opacity_function")
    )
    color_range = TimeSeries(ListOrArray(minlen=2, maxlen=2, empty_ok=True)).tag(
        sync=True
    )
    samples = TimeSeries(Float()).tag(sync=True)
    alpha_coef = TimeSeries(Float()).tag(sync=True)
    gradient_step = TimeSeries(Float()).tag(sync=True)

    @validate("samples", "gradient_step")
    def _validate_positive(self, proposal):
        if proposal["value"] <= 0:
            raise TraitError(
                "%s must be positive, got %r" % (proposal["trait"].name, proposal["value"])
            )
        return proposal["value"]
    roughness = TimeSeries(Float(default_value=0.25, min=0.0, max=1.0)).tag(sync=True)
    metalness = TimeSeries(Float(default_value=0.0, min=0.0, max=1.0)).tag(sync=True)
    light_scale = TimeSeries(Float(default_value=1.0, min=0.0)).tag(sync=True)
    scattering_anisotropy = Float(default_value=0.85, min=-0.95, max=0.95).tag(sync=True)
    shadow = TimeSeries(Unicode()).tag(sync=True)
    shadow_res = TimeSeries(Int(min=31, max=513, default_value=128)).tag(sync=True)
    shadow_delay = TimeSeries(Float()).tag(sync=True)
    interpolation = TimeSeries(Bool()).tag(sync=True)
    mask = Array(dtype=np.uint8).tag(sync=True, **array_serialization_wrap("mask"))
    mask_opacities = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("mask_opacities")
    )
    model_matrix = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("model_matrix")
    )

    _color_range_sources = ("volume",)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.set_trait("type", "Volume")

    @validate("volume")
    def _validate_volume(self, proposal):
        return volume_dtype(proposal["value"])

    def shadow_map_update(self, direction=None):
        """Request updating the shadow map in browser."""

        self.send({"msg_type": "shadow_map_update", "direction": direction})

    def get_bounding_box(self):
        return get_bounding_box(self.model_matrix)


class MIP(ChunkedVolume, Drawable):
    """
    3D volumetric data.

    By default, the volume are a grid inscribed in the -0.5 < x, y, z < 0.5 cube
    regardless of the passed voxel array shape (aspect ratio etc.).

    Attributes:
        volume: `array_like`.
            3D array of `float`, indexed as [z, y, x].
        chunks: `list`.
            The volume as chunks of a mostly empty space instead of volume: dicts
            {data: 3D array indexed [z, y, x], coord: [x, y, z] of its first voxel}.
        space_size: `array_like`.
            Size [x, y, z] in voxels of the space the chunks lie in.
        fill_value: `float`.
            Value read wherever no chunk is. A NaN inside a chunk is no data and never the maximum.
        color_map: `array_like`.
            A list of float quadruplets (attribute value, R, G, B), sorted by attribute value. The first
            quadruplet should have value 0.0, the last 1.0; R, G, B are RGB color components in the range 0.0 to 1.0.
        opacity_function: `array`.
            A list of float tuples (attribute value, opacity), sorted by attribute value. The first
            typles should have value 0.0, the last 1.0; opacity is in the range 0.0 to 1.0.
        color_range: `list`.
            A pair [min_value, max_value], which determines the levels of color attribute mapped
            to 0 and 1 in the color map respectively.
        samples: `float`.
            Number of iteration per 1 unit of space.
        gradient_step: `float`.
            Distance the finite differences of the shading gradient are taken over, as a fraction
            of the mean edge of the volume's box.
        roughness: `float`.
            Roughness of the specular highlight of the isodensity surface (GGX), 0.0-1.0.
        metalness: `float`.
            Metalness of the specular highlight: 0.0 dielectric, 1.0 metal tinted
            by the transfer-function colour.
        interpolation: `bool`.
            Whether the ray march should interpolate the data or read the nearest voxel.
        mask: `array_like`.
            3D array of `int` in range (0, 255), indexed as [z, y, x].
        mask_opacities: `array_like`.
            List of opacity values for mask.
        model_matrix: `array_like`.
            4x4 model transform matrix.
    """

    type = Unicode(read_only=True).tag(sync=True)
    volume = TimeSeries(Array()).tag(sync=True, **array_serialization_wrap("volume"))
    color_map = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("color_map")
    )
    opacity_function = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("opacity_function")
    )
    color_range = TimeSeries(ListOrArray(minlen=2, maxlen=2, empty_ok=True)).tag(
        sync=True
    )
    gradient_step = TimeSeries(Float()).tag(sync=True)

    @validate("samples", "gradient_step")
    def _validate_positive(self, proposal):
        if proposal["value"] <= 0:
            raise TraitError(
                "%s must be positive, got %r" % (proposal["trait"].name, proposal["value"])
            )
        return proposal["value"]
    samples = TimeSeries(Float()).tag(sync=True)
    roughness = TimeSeries(Float(default_value=0.25, min=0.0, max=1.0)).tag(sync=True)
    metalness = TimeSeries(Float(default_value=0.0, min=0.0, max=1.0)).tag(sync=True)
    interpolation = TimeSeries(Bool()).tag(sync=True)
    mask = Array(dtype=np.uint8).tag(sync=True, **array_serialization_wrap("mask"))
    mask_opacities = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("mask_opacities")
    )
    model_matrix = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("model_matrix")
    )

    _color_range_sources = ("volume",)

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.set_trait("type", "MIP")

    @validate("volume")
    def _validate_volume(self, proposal):
        return volume_dtype(proposal["value"])

    def get_bounding_box(self):
        return get_bounding_box(self.model_matrix)


class Voxels(DrawableWithVoxelCallback):
    """
    3D volumetric data.

    Different grid size, shape and rotation can be obtained using model_matrix.

    Attributes:
        voxels: `array_like`.
            3D array of `int` in range (0, 255), indexed as [z, y, x].
            0 means empty voxel, 1 and above refer to consecutive color_map entries.
        color_map: `array_like`.
            Flat array of `int` packed RGB colors (0xff0000 is red, 0xff is blue).

            The color defined at index i is for voxel value (i+1), e.g.:

           | color_map = [0x0000ff, 0xff0000]
           | voxels =
           | [
           | 0, # empty voxel
           | 1, # blue voxel
           | 2  # red voxel
           | ]

        model_matrix: `array_like`.
            4x4 model transform matrix.
        wireframe: `bool`.
            Whether mesh should display as wireframe.
        opacity: `float`.
            Opacity of voxels.
        roughness: `float`.
            Roughness of the material.
        metalness: `float`.
            Metalness of the material.
        outlines: `bool`.
            Whether mesh should display with outlines.
        outlines_color: `int`.
            Packed RGB color of the resulting outlines (0xff0000 is red, 0xff is blue)
    """

    type = Unicode(read_only=True).tag(sync=True)
    voxels = Array(dtype=np.uint8).tag(sync=True, **array_serialization_wrap("voxels"))
    color_map = Array(dtype=np.uint32).tag(
        sync=True, **array_serialization_wrap("color_map")
    )
    wireframe = Bool().tag(sync=True)
    outlines = Bool().tag(sync=True)
    outlines_color = Int(min=0, max=0xFFFFFF).tag(sync=True)
    opacity = TimeSeries(Float(min=0.0, max=1.0, default_value=1.0)).tag(sync=True)
    roughness = TimeSeries(Float(default_value=0.4, min=0.0, max=1.0)).tag(sync=True)
    metalness = TimeSeries(Float(default_value=0.0, min=0.0, max=1.0)).tag(sync=True)
    model_matrix = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("model_matrix")
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.set_trait("type", "Voxels")

    def get_bounding_box(self):
        return get_bounding_box(self.model_matrix)


class SparseVoxels(DrawableWithVoxelCallback):
    """
    3D volumetric data.

    By default, the voxels are a grid inscribed in the -0.5 < x, y, z < 0.5 cube
    regardless of the passed voxel array shape (aspect ratio etc.).
    Different grid size, shape and rotation can be obtained using the model_matrix.

    Attributes:
        sparse_voxels: `array_like`.
            2D array of `coords` in format [[x,y,z,v],[x,y,z,v]].
            v = 0 means empty voxel, 1 and above refer to consecutive color_map entries.
        space_size: `array_like`.
            Width, Height, Length of space
        color_map: `array_like`.
            Flat array of `int` packed RGB colors (0xff0000 is red, 0xff is blue).
        model_matrix: `array_like`.
            4x4 model transform matrix.
        wireframe: `bool`.
            Whether mesh should display as wireframe.
        opacity: `float`.
            Opacity of voxels.
        roughness: `float`.
            Roughness of the material.
        metalness: `float`.
            Metalness of the material.
        outlines: `bool`.
            Whether mesh should display with outlines.
        outlines_color: `int`.
            Packed RGB color of the resulting outlines (0xff0000 is red, 0xff is blue)
    """

    type = Unicode(read_only=True).tag(sync=True)
    sparse_voxels = (
        Array(dtype=np.uint16)
        .tag(sync=True, **array_serialization_wrap("sparse_voxels"))
        .valid(sparse_voxels_validation())
    )
    space_size = (
        Array(dtype=np.uint32)
        .tag(sync=True, **array_serialization_wrap("space_size"))
        .valid(shape_validation(3))
    )
    color_map = Array(dtype=np.uint32).tag(
        sync=True, **array_serialization_wrap("color_map")
    )
    wireframe = Bool().tag(sync=True)
    outlines = Bool().tag(sync=True)
    outlines_color = Int(min=0, max=0xFFFFFF).tag(sync=True)
    opacity = TimeSeries(Float(min=0.0, max=1.0, default_value=1.0)).tag(sync=True)
    roughness = TimeSeries(Float(default_value=0.4, min=0.0, max=1.0)).tag(sync=True)
    metalness = TimeSeries(Float(default_value=0.0, min=0.0, max=1.0)).tag(sync=True)
    model_matrix = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("model_matrix")
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.set_trait("type", "SparseVoxels")

    def get_bounding_box(self):
        return get_bounding_box(self.model_matrix)


class VoxelsGroup(DrawableWithVoxelCallback):
    """
    3D volumetric data.

    By default, the voxels are a grid inscribed in the -0.5 < x, y, z < 0.5 cube
    regardless of the passed voxel array shape (aspect ratio etc.).
    Different grid size, shape and rotation can be obtained using the model_matrix.

    Attributes:
        voxels_group: `array_like`.
            List of `chunks` in format {voxels: np.array, coord: [x,y,z], multiple: number}.
        space_size: `array_like`.
            Width, Height, Length of space
        color_map: `array_like`.
            Flat array of `int` packed RGB colors (0xff0000 is red, 0xff is blue).
        model_matrix: `array_like`.
            4x4 model transform matrix.
        wireframe: `bool`.
            Whether mesh should display as wireframe.
        opacity: `float`.
            Opacity of voxels.
        roughness: `float`.
            Roughness of the material.
        metalness: `float`.
            Metalness of the material.
        outlines: `bool`.
            Whether mesh should display with outlines.
        outlines_color: `int`.
            Packed RGB color of the resulting outlines (0xff0000 is red, 0xff is blue)
    """

    type = Unicode(read_only=True).tag(sync=True)

    _hold_remeshing = Bool(default_value=False).tag(sync=True)

    voxels_group = List(default_value=[]).tag(
        sync=True, **array_serialization_wrap("voxels_group")
    )
    chunks_ids = List(default_value=[]).tag(sync=True)

    space_size = Array(dtype=np.uint32).tag(
        sync=True, **array_serialization_wrap("space_size")
    )
    color_map = Array(dtype=np.uint32).tag(
        sync=True, **array_serialization_wrap("color_map")
    )
    wireframe = Bool().tag(sync=True)
    outlines = Bool().tag(sync=True)
    outlines_color = Int(min=0, max=0xFFFFFF).tag(sync=True)
    opacity = TimeSeries(Float(min=0.0, max=1.0, default_value=1.0)).tag(sync=True)
    roughness = TimeSeries(Float(default_value=0.4, min=0.0, max=1.0)).tag(sync=True)
    metalness = TimeSeries(Float(default_value=0.0, min=0.0, max=1.0)).tag(sync=True)
    model_matrix = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("model_matrix")
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.set_trait("type", "VoxelsGroup")

    def get_bounding_box(self):
        return get_bounding_box(self.model_matrix)
