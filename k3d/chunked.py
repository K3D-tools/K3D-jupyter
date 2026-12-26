"""Volumes kept as chunks of a mostly empty space, the way chunky3d's Sparse keeps them.

A chunk source is recognised by what it offers, so chunky3d is not a dependency:

    shape                 (z, y, x) of the whole space, in voxels
    chunks                (z, y, x) of one chunk
    kchunks_initialized   keys (iz, iy, ix) of the chunks that hold data
    get_chunk(key)        the voxels of one chunk, indexed [z, y, x]
    fill_value            optional, what the space reads where no chunk is (0)
    origin, spacing       optional, (x, y, z) of voxel (0, 0, 0) and the voxel size
"""

import numpy as np

from .helpers import check_attribute_color_range

_REQUIRED = ("shape", "chunks", "kchunks_initialized", "get_chunk")


def is_chunked(source):
    """Whether source offers the chunk protocol described in this module."""
    return all(hasattr(source, name) for name in _REQUIRED)


def _fill_value(source):
    fill = getattr(source, "fill_value", 0)

    try:
        fill = float(fill)
    except (TypeError, ValueError):
        return 0.0

    # NaN and infinities cannot travel as a number; holes read as 0 in the browser anyway
    return fill if np.isfinite(fill) else 0.0


# integers a 3D texture is built from as they are; the rest would be misread, so they go as float32
_INTEGERS = (np.dtype(np.uint8), np.dtype(np.int16), np.dtype(np.int32))


def _holds(dtype, fill):
    """Whether a voxel of this dtype can store the fill value of the space around it."""
    if dtype.kind == "f":
        return abs(fill) <= np.finfo(dtype).max

    limits = np.iinfo(dtype)

    return fill == int(fill) and limits.min <= fill <= limits.max


def _wire_dtype(dtype, dtypes, fill):
    """The dtype a chunk travels in: its own when the browser reads it and it holds the fill
    value, which is packed next to the voxels; else float32."""
    dtype = np.dtype(np.uint8) if np.dtype(dtype).kind == "b" else np.dtype(dtype)

    if (dtype in dtypes or dtype in _INTEGERS) and _holds(dtype, fill):
        return dtype

    return np.dtype(np.float32)


def chunked_traits(source, dtypes=(np.float32,)):
    """The chunks of a source, as the traits of a chunked object.

    Parameters
    ----------
    source : object
        A chunk source, see the module docstring.
    dtypes : tuple
        Float dtypes the receiving object reads as they are; other floats travel as float32.

    Returns
    -------
    dict
        chunks: list of {data: array [z, y, x], coord: [x, y, z] of its first voxel},
        space_size: [x, y, z] in voxels, fill_value: float.
    """
    dtypes = tuple(np.dtype(d) for d in dtypes)
    shape = tuple(int(s) for s in source.shape)
    size = tuple(int(s) for s in source.chunks)

    if len(shape) != 3 or len(size) != 3:
        raise ValueError(f"a chunked volume is 3D: shape {shape}, chunks {size}")

    fill = _fill_value(source)
    fill_is_number = fill == getattr(source, "fill_value", 0)
    chunks = []

    for key in sorted(tuple(int(k) for k in key) for key in source.kchunks_initialized):
        data = np.asarray(source.get_chunk(key))

        if data.shape != size:
            raise ValueError(f"chunk {key} has shape {data.shape}, expected {size}")

        # a chunk that only repeats the fill value says nothing the space around it does not; nor
        # does one of holes, unless the space reads as a number: a hole in it is no data
        repeats = data == fill

        if data.dtype.kind == "f" and not fill_is_number:
            repeats |= ~np.isfinite(data)

        if np.all(repeats):
            continue

        chunks.append({
            "data": np.ascontiguousarray(data, dtype=_wire_dtype(data.dtype, dtypes, fill)),
            "coord": np.array([key[2] * size[2], key[1] * size[1], key[0] * size[0]], np.uint32),
        })

    # one is needed to tell a chunked object from an empty dense one
    if not chunks:
        chunks.append({
            "data": np.full(size, fill, np.float32),
            "coord": np.zeros(3, np.uint32),
        })

    return {
        "chunks": chunks,
        "space_size": np.array(shape[::-1], np.uint32),
        "fill_value": fill,
    }


def chunked_color_range(traits, color_range=None):
    """The range a colormap spans over chunked data: the one given, else what the data holds."""
    held = {i: chunk["data"] for i, chunk in enumerate(traits["chunks"])}
    held["fill"] = np.array([traits["fill_value"]])

    return check_attribute_color_range(held, color_range)


def chunked_bounds(source, cell_centred=False):
    """Bounds of a source from its origin and spacing, None when it has neither.

    Parameters
    ----------
    source : object
        A chunk source.
    cell_centred : bool
        False spans the first to the last voxel centre, which is where a surface walked between
        samples lives. True adds half a voxel on each side, the box the voxels themselves fill.
    """
    origin = getattr(source, "origin", None)
    spacing = getattr(source, "spacing", None)

    if origin is None or spacing is None:
        return None

    origin = np.asarray(origin, np.float64)
    spacing = np.asarray(spacing, np.float64)
    count = np.asarray(source.shape[::-1], np.float64)
    low = origin - (0.5 * spacing if cell_centred else 0.0)
    high = origin + spacing * (count - 1) + (0.5 * spacing if cell_centred else 0.0)

    return [low[0], high[0], low[1], high[1], low[2], high[2]]


def has_bounds(kwargs):
    """Whether the caller placed the object themselves."""
    names = ("transform", "bounds", "model_matrix", "xmin", "xmax", "ymin", "ymax", "zmin", "zmax")

    return any(name in kwargs for name in names)
