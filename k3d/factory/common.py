"""Common constants and utilities for factory functions."""

from ..colormaps import matplotlib_color_maps
from ..objects.base import DEFAULT_COLOR

# _default_color is read by the other factory modules and re-exported by k3d itself
__all__ = ["_default_color", "default_colormap", "nice_colors"]

# Default colors and constants
_default_color = DEFAULT_COLOR  # blue
nice_colors = (
    0xE6194B,
    0x3CB44B,
    0xFFE119,
    0x0082C8,
    0xF58231,
    0x911EB4,
    0x46F0F0,
    0xF032E6,
    0xD2F53C,
    0xFABEBE,
    0x008080,
    0xE6BEFF,
    0xAA6E28,
    0xFFFAC8,
    0x800000,
    0xAAFFC3,
    0x808000,
    0xFFD8B1,
    0x000080,
    0x808080,
    0xFFFFFF,
    0x000000,
)

default_colormap = matplotlib_color_maps.Inferno
