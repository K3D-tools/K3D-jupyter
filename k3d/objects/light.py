"""Light sources for K3D."""

import numpy as np
from traitlets import Bool, CaselessStrEnum, Unicode

from ..helpers import Array, Float, Int, array_serialization_wrap
from .base import Drawable, TimeSeries

LIGHT_TYPES = ("point", "spot", "directional", "area")


class Light(Drawable):
    """
    A light source: a point, a spot, a directional light or an emitting rectangle or disk.

    Attributes:
        light_type: `str`.
            'point', 'spot', 'directional' or 'area'.
        position: `array_like`.
            (x, y, z) of the light. For a directional light only the direction from position
            to target counts.
        target: `array_like`.
            (x, y, z) the spot, directional and area lights point at.
        color: `int`.
            Packed RGB color of the light.
        intensity: `float`.
            Strength of the light, in three.js's physical units: candela for point and spot
            lights, lux for a directional light and nits for an area light.
        distance: `float`.
            Range of point and spot lights; 0 means no limit.
        decay: `float`.
            How fast point and spot lights fall off with distance; 2 is physical.
        angle: `float`.
            Half-angle of a spot light's cone, in degrees.
        penumbra: `float`.
            Fraction [0, 1] of the spot cone over which it fades out.
        radius: `float`.
            Radius of a spot light's emitter, for soft shadows (cinematic renderer).
        width: `float`.
            Width of an area light.
        height: `float`.
            Height of an area light.
        circular: `bool`.
            Whether an area light is a disk inscribed in its rectangle (cinematic renderer).
        visible_to_camera: `bool`.
            Whether the camera sees an area light's surface (cinematic renderer).
        model_matrix: `array_like`.
            4x4 model transform matrix, applied to position and target.
    """

    type = Unicode(read_only=True).tag(sync=True)
    light_type = CaselessStrEnum(LIGHT_TYPES, default_value="point").tag(sync=True)
    position = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("position")
    )
    target = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("target")
    )
    color = TimeSeries(Int(min=0, max=0xFFFFFF, default_value=0xFFFFFF)).tag(sync=True)
    intensity = TimeSeries(Float(min=0.0, default_value=1.0)).tag(sync=True)
    distance = TimeSeries(Float(min=0.0, default_value=0.0)).tag(sync=True)
    decay = TimeSeries(Float(min=0.0, default_value=2.0)).tag(sync=True)
    angle = TimeSeries(Float(min=0.0, max=90.0, default_value=30.0)).tag(sync=True)
    penumbra = TimeSeries(Float(min=0.0, max=1.0, default_value=0.0)).tag(sync=True)
    radius = TimeSeries(Float(min=0.0, default_value=0.0)).tag(sync=True)
    width = TimeSeries(Float(min=0.0, default_value=1.0)).tag(sync=True)
    height = TimeSeries(Float(min=0.0, default_value=1.0)).tag(sync=True)
    circular = Bool(False).tag(sync=True)
    visible_to_camera = Bool(False).tag(sync=True)
    model_matrix = TimeSeries(Array(dtype=np.float32)).tag(
        sync=True, **array_serialization_wrap("model_matrix")
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.set_trait("type", "Light")

    def get_bounding_box(self):
        # a light has no extent: it must not pull the camera out to wherever it stands
        return None
