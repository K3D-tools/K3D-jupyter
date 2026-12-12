from typing import Any, Optional
from typing import Dict as TypingDict
from typing import List as TypingList

import ipywidgets as widgets
import numpy as np
from IPython.display import display
from traitlets import Unicode, validate

from ._widget import K3DAnyWidget
from .colormaps import paraview_color_maps
from .helpers import Array, Int, array_serialization_wrap


class TF_editor(K3DAnyWidget):
    _kind = Unicode("tf_editor").tag(sync=True)


    # readonly (specified at creation)
    height = Int().tag(sync=True)

    # read-write
    color_map = Array(dtype=np.float32).tag(
        sync=True, **array_serialization_wrap("color_map")
    )
    opacity_function = Array(dtype=np.float32).tag(
        sync=True, **array_serialization_wrap("opacity_function")
    )

    def __init__(
            self,
            height: int,
            color_map: np.ndarray,
            opacity_function: np.ndarray,
            *args: Any,
            **kwargs: Any,
    ) -> None:
        super().__init__()

        self.height = height

        with self.hold_trait_notifications():
            self.color_map = color_map
            self.opacity_function = opacity_function

        self.outputs: TypingList[widgets.Output] = []

    def display(self, **kwargs: Any) -> None:
        output = widgets.Output()

        with output:
            display(self, **kwargs)

        self.outputs.append(output)

        display(output)

    def close(self) -> None:
        for output in self.outputs:
            output.clear_output()

        self.outputs = []

    def __getitem__(self, name: str) -> Any:
        return getattr(self, name)

    @validate("color_map")
    def _validate_color_map(self, proposal: TypingDict[str, Any]) -> np.ndarray:
        if proposal["value"].shape == () or proposal["value"].size == 0:
            return proposal["value"]

        # ravel first: a colormap given as (N, 4) slices by row with [::4], mixing positions
        # and RGB values and leaving the remaining rows unscaled
        positions = proposal["value"].ravel()[::4]
        cm_min, cm_max = np.min(positions), np.max(positions)

        if (cm_min == 0.0 and cm_max == 1.0) or cm_min == cm_max:
            return proposal["value"]

        # a C-contiguous copy: the trait casts without copying when the dtype already matches,
        # and ravel() on a C-contiguous array returns a view so rescaling preserves shape
        value = np.array(proposal["value"], copy=True, order="C")
        value.ravel()[::4] = (value.ravel()[::4] - cm_min) / (cm_max - cm_min)

        return value

    @validate("opacity_function")
    def _validate_opacity_function(self, proposal: TypingDict[str, Any]) -> np.ndarray:
        if proposal["value"].shape == () or proposal["value"].size == 0:
            return proposal["value"]

        positions = proposal["value"].ravel()[::2]
        of_min, of_max = np.min(positions), np.max(positions)

        if (of_min == 0.0 and of_max == 1.0) or of_min == of_max:
            return proposal["value"]

        # a copy, for the same reason as the colormap above
        value = np.array(proposal["value"], copy=True, order="C")
        value.ravel()[::2] = (value.ravel()[::2] - of_min) / (of_max - of_min)

        return value


def transfer_function_editor(
        color_map: np.ndarray = paraview_color_maps.Jet,
        opacity_function: Optional[np.ndarray] = None,
        height: int = 300,
) -> TF_editor:
    """Create a K3D Transfer function editor widget.

    Arguments:
        height: `int`.
            Height of the widget in pixels.
        color_map: `array`.
            A list of float quadruplets (attribute value, R, G, B), sorted by attribute value. The first
            quadruplet should have value 0.0, the last 1.0; R, G, B are RGB color components in the range 0.0 to 1.0.
        opacity_function: `array`.
            A list of float tuples (attribute value, opacity), sorted by attribute value. The first
            typles should have value 0.0, the last 1.0; opacity is in the range 0.0 to 1.0.
    """
    if opacity_function is None:
        values = np.asarray(color_map, dtype=np.float32).ravel()[::4]
        opacity_function = np.array(
            [np.min(values), 0.0, np.max(values), 1.0], dtype=np.float32
        )

    return TF_editor(height, color_map, opacity_function)
