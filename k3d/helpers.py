"""Utilities module."""

import base64
import itertools
import logging
import os
import ssl
import zlib
from typing import Any, Optional, Tuple, Union
from typing import Dict as TypingDict
from typing import List as TypingList
from urllib.error import URLError
from urllib.request import Request, urlopen

import msgpack
import numpy as np
from traitlets import Float as _TraitFloat
from traitlets import Int as _TraitInt
from traitlets import TraitError
from traittypes import Array as _TraitArray

from ._protocol import get_protocol

# Set up module-level logger
logger = logging.getLogger(__name__)


if not logger.hasHandlers():
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s in %(module)s: %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


def check_unsigned_range(value: np.ndarray, target: np.dtype) -> None:
    """Raise TraitError if casting `value` into the unsigned dtype `target` would wrap.

    The cast happens before any .valid() validator runs: -1 reaches a validator promising to
    reject it as 65535, and 256 into a uint8 array becomes 0, an empty voxel.
    """
    target = np.dtype(target)

    if target.kind != "u" or value.dtype.kind not in "iuf" or not value.size:
        return

    if value.dtype.kind in "if" and (value < 0).any():
        raise TraitError("Negative values cannot be stored in a %s array" % target.name)

    # an unsigned array no wider than the target cannot overflow, so skip the scan
    if value.dtype.kind == "u" and value.dtype.itemsize <= target.itemsize:
        return

    limit = 2 ** (8 * target.itemsize)

    if (value >= limit).any():
        raise TraitError(
            "Values above %d cannot be stored in a %s array" % (limit - 1, target.name)
        )


def float_array(value: Any) -> np.ndarray:
    """A float32 copy of `value`, NaN where a mask hides it: a mask does not reach the browser."""
    if isinstance(value, np.ma.MaskedArray):
        return value.astype(np.float32).filled(np.nan)

    return np.array(value, np.float32)


def unmasked_voxels(value: Any) -> Any:
    """Voxels with 0, an empty one, where a mask hides them."""
    return value.filled(0) if isinstance(value, np.ma.MaskedArray) else value


class Array(_TraitArray):
    """Array trait that converts silently in three cases: masked floats become NaN, float64 is
    narrowed to the float32 the GPU takes, and a dtype differing only in byte order (legacy VTK files are big-endian),
    which traittypes reports as 'float32 does not match float32' because it names dtypes
    without their order. Any other mismatch still warns.
    """

    def validate(self, obj, value):
        if isinstance(value, dict):
            raise TraitError("%s does not take a time series" % self.name)

        if isinstance(value, np.ma.MaskedArray) and np.dtype(self.dtype or value.dtype).kind == "f":
            value = float_array(value) if self.dtype is not None else value.filled(np.nan)
        elif self.dtype is not None and np.dtype(self.dtype) == np.uint8:
            value = unmasked_voxels(value)
        elif self.dtype is None and np.ma.is_masked(value) and value.ndim < 4:
            # integers have no NaN; four axes are measured colours, which have no hole to show
            value = float_array(value)

        if isinstance(value, np.ndarray):
            # a memmap or another subclass would be reported as a dtype that does not match
            value = np.asarray(value)

        if self.dtype is not None and isinstance(value, np.ndarray):
            target = np.dtype(self.dtype)

            check_unsigned_range(value, target)

            if target == np.float32 and value.dtype == np.float64:
                value = value.astype(np.float32)
            elif value.dtype != target and value.dtype.name == target.name:
                value = value.astype(target)

        return super().validate(obj, value)


class Float(_TraitFloat):
    """Float trait that also takes numpy scalars: np.float64 subclasses Python float and
    passes traitlets, np.float32 does not."""

    def validate(self, obj, value):
        if isinstance(value, (np.floating, np.integer)):
            value = float(value)

        return super().validate(obj, value)


class Int(_TraitInt):
    """An Int trait that also takes numpy integers, which are not Python ints."""

    def validate(self, obj, value):
        if isinstance(value, np.integer):
            value = int(value)

        return super().validate(obj, value)


COMM_BUDGET_BYTES = 64 * 1024 * 1024


# pylint: disable=unused-argument
# noinspection PyUnusedLocal
def array_to_json(
        ar: np.ndarray, compression_level: int = 0, force_contiguous: bool = True
) -> Union[str, TypingDict[str, Any]]:
    """
    Return the serialization of a numpy array.

    Payloads whose narrowed byte size exceeds `COMM_BUDGET_BYTES` (64 MiB) are
    zlib-compressed at level 1 when `compression_level <= 0` so the widget comm
    never carries a raw buffer above that budget.

    Parameters
    ----------
    ar : ndarray
        A numpy array.
    compression_level : int, optional
        Level of compression [-1, 9], by default 0. Payloads larger than
        `COMM_BUDGET_BYTES` use level 1 when `compression_level <= 0`.
    force_contiguous : bool, optional
        Make the array contiguous in memory, by default True.

    Returns
    -------
    dict or str
        Binary data of the array with its dtype and shape, or a base64 string if protocol is 'text'.

    Raises
    ------
    ValueError
        If the dtype is unsupported or the serialized payload exceeds `COMM_BUDGET_BYTES`.
    """
    if ar.dtype.kind not in ["u", "i", "f"]:  # ints and floats
        logger.error(f"Unsupported dtype: {ar.dtype}")
        raise ValueError(f"Unsupported dtype: {ar.dtype}")

    if ar.dtype == np.float64:  # WebGL does not support float64
        logger.debug("Converting float64 array to float32 for WebGL compatibility.")
        ar = ar.astype(np.float32)
    elif ar.dtype.kind == "f" and ar.dtype.itemsize > 8:  # np.longdouble
        ar = ar.astype(np.float32)
    elif ar.dtype == np.int64:  # JS does not support int64
        logger.debug("Converting int64 array to int32 for JS compatibility.")
        ar = ar.astype(np.int32)
    elif ar.dtype == np.uint64:  # the JS deserializer has no uint64 typed array
        logger.debug("Converting uint64 array to uint32 for JS compatibility.")
        ar = ar.astype(np.uint32)

    # JS typed arrays read a buffer little-endian and the deserializer keys off str(dtype),
    # which for a big-endian array is '>f4' - a key typesToArray does not have
    if ar.dtype.byteorder == ">":
        ar = ar.astype(ar.dtype.newbyteorder("<"))

    # make sure it's contiguous
    if force_contiguous and not ar.flags["C_CONTIGUOUS"]:
        ar = np.ascontiguousarray(ar)

    # ravel, not flatten: contiguity is already ensured above, so this is a view, while flatten
    # copies unconditionally. The uncompressed buffer therefore aliases the caller's array.
    flat = ar.ravel()
    if compression_level > 0:
        level = compression_level
    elif flat.nbytes > COMM_BUDGET_BYTES:
        level = 1
    else:
        level = 0

    if level > 0:
        compressed = zlib.compress(flat, level)
        if len(compressed) > COMM_BUDGET_BYTES:
            raise ValueError(
                f"Serialized array exceeds the {COMM_BUDGET_BYTES}-byte comm budget "
                f"({flat.nbytes} bytes raw, {len(compressed)} bytes compressed); "
                "cast to float16 to halve the array on the wire"
            )
        ret = {
            "compressed_data": compressed,
            "dtype": str(ar.dtype),
            "shape": ar.shape,
        }
    else:
        ret = {
            "data": memoryview(flat),
            "dtype": str(ar.dtype),
            "shape": ar.shape,
        }

    if get_protocol() == "text":
        return "base64_" + base64.b64encode(
            msgpack.packb(ret, use_bin_type=True)
        ).decode("ascii")
    return ret


# noinspection PyUnusedLocal
def json_to_array(
        value: Optional[TypingDict[str, Any]], obj: Optional[Any] = None
) -> Optional[np.ndarray]:
    """
    Return numpy array from serialization.

    Parameters
    ----------
    value : dict
        Binary data of an array with its dtype and shape.
    obj : dict, optional
        Object, by default None.

    Returns
    -------
    ndarray or None
        Numpy array or None.
    """
    if value:
        data = (value["data"] if "data" in value
                else bytearray(zlib.decompress(value["compressed_data"])))

        ar = np.frombuffer(data, dtype=value["dtype"]).reshape(value["shape"])

        if not ar.flags["WRITEABLE"]:
            ar = ar.copy()

        return ar
    return None


def to_plain(value: Any) -> Any:
    """`value` with numpy types, nested ones too, replaced by plain Python equivalents."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {to_plain(k) if isinstance(k, np.generic) else k: to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_plain(v) for v in value]
    return value


def _is_wide(ar: np.ndarray) -> bool:
    """Whether an array holds integers beyond the 32 bits it would travel in."""
    if ar.dtype.kind not in "ui" or ar.dtype.itemsize < 8 or not ar.size:
        return False

    wire = np.iinfo(np.int32 if ar.dtype.kind == "i" else np.uint32)

    return ar.min() < wire.min or ar.max() > wire.max


def to_json(
        name: str, input: Any, obj: Optional[Any] = None, compression_level: int = 0
) -> Any:
    """
    Return JSON object serialization.

    Parameters
    ----------
    name : str
        Name of the property.
    input : Any
        Input data to serialize.
    obj : Any, optional
        Object containing property, by default None.
    compression_level : int, optional
        Compression level, by default 0.

    Returns
    -------
    Any
        Serialized JSON object.
    """
    if hasattr(obj, "compression_level"):
        compression_level = obj.compression_level

    # click_callback/hover_callback: the browser only needs to know a handler is attached, and
    # the function itself has no serialization. Matches what callback_serialization_wrap sends
    # on the widget path, which this one has to agree with.
    if callable(input):
        return True

    if isinstance(input, dict):
        property = None if obj is None else obj[name]
        ret = {}
        for key, value in input.items():
            ret[str(key)] = to_json(key, value, property, compression_level)

        return ret
    # no typed array for it in the browser: booleans, strings and objects travel as a list
    # and integers wider than its arrays keep their value that way
    if isinstance(input, np.ndarray) and (input.dtype.kind not in "uif" or _is_wide(input)):
        return to_json(name, input.tolist(), obj, compression_level)
    if isinstance(input, (list, tuple)):
        property = None if obj is None else obj[name]
        return [
            to_json(idx, v, property, compression_level) for idx, v in enumerate(input)
        ]
    if isinstance(input, bytes):
        return array_to_json(np.frombuffer(input, dtype=np.uint8), compression_level)
    if isinstance(input, np.ndarray):
        return array_to_json(input, compression_level)
    if isinstance(input, np.generic):
        return input.tolist()
    return input


def from_json(input: Any, obj: Optional[Any] = None) -> Any:
    """
    Return JSON object deserialization.

    Parameters
    ----------
    input : Any
        Input data to deserialize.
    obj : Any, optional
        Object, by default None.

    Returns
    -------
    Any
        Deserialized object.
    """
    if isinstance(input, str) and input[0:7] == "base64_":
        input = msgpack.unpackb(base64.b64decode(input[7:]))

    if (
            isinstance(input, dict)
            and "dtype" in input
            and isinstance(input.get("data", input.get("compressed_data")), (bytes, bytearray, memoryview))
            and "shape" in input
    ):
        return json_to_array(input, obj)
    if isinstance(input, list):
        return [from_json(i, obj) for i in input]
    if isinstance(input, dict):
        ret = {}
        for key, value in input.items():
            ret[key] = from_json(value, obj)

        return ret
    return input


def environment_to_json(value: Any, obj: Optional[Any] = None) -> Any:
    """Preset names travel as strings, user maps as a typed array."""
    if value is None or isinstance(value, str):
        return value

    data = array_to_json(np.ascontiguousarray(np.asarray(value, dtype=np.float32)))
    name = getattr(obj, "_environment_catalog_name", None)

    if name is not None:
        data["name"] = name

    return data


def environment_from_json(value: Any, obj: Optional[Any] = None) -> Any:
    if value is None or isinstance(value, str):
        return value
    return json_to_array(value)


def array_serialization_wrap(name: str) -> TypingDict[str, Any]:
    """
    Return a wrap of the serialization and deserialization functions for array objects.

    Parameters
    ----------
    name : str
        Name of the property.

    Returns
    -------
    dict
        Dictionary with 'to_json' and 'from_json' functions.
    """
    return {
        "to_json": (lambda input, obj: to_json(name, input, obj)),
        "from_json": from_json,
    }


def callback_serialization_wrap(name: str) -> TypingDict[str, Any]:
    """
    Return a wrap of the serialization and deserialization functions for mouse actions.

    Parameters
    ----------
    name : str
        Name of the property.

    Returns
    -------
    dict
        Dictionary with 'to_json' and 'from_json' functions.
    """
    return {
        "to_json": (lambda input, obj: obj[name] is not None),
        "from_json": from_json,
    }


# leading bytes of the image formats a browser decodes, by the name image/<name> takes
IMAGE_SIGNATURES = (
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"\xff\xd8\xff", "jpeg"),
    (b"GIF87a", "gif"),
    (b"GIF89a", "gif"),
    (b"BM", "bmp"),
)


def image_format(data: Optional[bytes]) -> Optional[str]:
    """The image/ MIME subtype of encoded image bytes, None unless PNG, JPEG, GIF, WebP or BMP."""
    if not data:
        return None

    head = bytes(data[:12])

    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"

    for signature, name in IMAGE_SIGNATURES:
        if head.startswith(signature):
            return name

    return None


SCREENSHOT_FORMATS = {"png": "image/png", "webp": "image/webp", "jpeg": "image/jpeg", "jpg": "image/jpeg"}


def screenshot_encoding(format: str = "png", quality: Optional[float] = None) -> Tuple[str, Optional[float]]:
    """The MIME type and quality a screenshot is encoded with, checked before the browser sees them.

    format is "png" (lossless, the default), "webp" or "jpeg" ("jpg" also accepted). quality
    is 0..1 for the lossy formats, None for the browser's own default (0.8 in Chromium); PNG
    has no quality setting, so passing one with it is an error rather than silently ignored.
    """
    key = str(format).lower()

    if key not in SCREENSHOT_FORMATS:
        raise ValueError(
            "screenshot format must be one of png, webp, jpeg, not %r" % (format,)
        )

    mime = SCREENSHOT_FORMATS[key]

    if quality is not None:
        if mime == "image/png":
            raise ValueError("PNG is lossless and takes no quality; use format='webp' or 'jpeg'")

        quality = float(quality)

        if not 0.0 <= quality <= 1.0:
            raise ValueError("screenshot quality must be within 0..1, not %r" % (quality,))

    return mime, quality


def pack_colors(colors: Any) -> Tuple[Any, Any]:
    """Packed 0xRRGGBB and alpha (or None) of (N, 3|4) colours - floats 0..1 or ints 0..255.

    A dict of keyframes is packed frame by frame and gives a dict of alphas.
    """
    if isinstance(colors, dict):
        frames = {time: pack_colors(frame) for time, frame in colors.items()}
        packed = {time: rgb for time, (rgb, _) in frames.items()}

        if all(alpha is None for _, alpha in frames.values()):
            return packed, None

        # a frame without a fourth column is opaque
        return packed, {
            time: np.ones(len(rgb), np.float32) if alpha is None else alpha
            for time, (rgb, alpha) in frames.items()
        }

    array = np.asarray(colors)

    if array.dtype == object:
        array = np.array(array.tolist())  # what the elements are, a number type

    if array.ndim != 2 or array.shape[1] not in (3, 4):
        return colors, None

    if np.issubdtype(array.dtype, np.floating):
        channels = np.clip(np.rint(array * 255.0), 0, 255).astype(np.uint32)
        alpha = array[:, 3].astype(np.float32) if array.shape[1] == 4 else None
    else:
        channels = np.clip(array, 0, 255).astype(np.uint32)
        alpha = (array[:, 3] / 255.0).astype(np.float32) if array.shape[1] == 4 else None

    packed = (channels[:, 0] << 16) | (channels[:, 1] << 8) | channels[:, 2]

    return packed.astype(np.uint32), alpha


def download(url: str) -> str:
    """
    Retrieve the file at url, save it locally and return its name.

    Parameters
    ----------
    url : str
        URL.

    Returns
    -------
    str
        File path.
    """
    basename = os.path.basename(url)
    if os.path.exists(basename):
        logger.info(f"File already exists locally: {basename}")
        return basename
    try:
        # some hosts answer the default "Python-urllib" User-Agent with 403/406
        request = Request(url, headers={"User-Agent": "K3D-jupyter", "Accept": "*/*"})

        try:
            with urlopen(request) as response:
                content = response.read()
        except URLError as error:
            # an unverified retry is acceptable here: public data, never credentials
            if not isinstance(getattr(error, "reason", None), ssl.SSLCertVerificationError):
                raise

            logger.warning(
                f"Certificate verification failed for {url} - retrying without it"
            )

            unverified = ssl.create_default_context()
            unverified.check_hostname = False
            unverified.verify_mode = ssl.CERT_NONE

            with urlopen(request, context=unverified) as response:
                content = response.read()

        # opened only now: a file left by a failed read would pass for a finished download
        with open(basename, "wb") as output:
            output.write(content)

        logger.info(f"Downloaded file from {url} to {basename}")
    except Exception as e:
        logger.error(f"Failed to download {url}: {e}")
        raise
    return basename


def nested_volume(value: Any) -> Any:
    """One volume written out as nested lists, as an array; anything else as it is.

    A list of volumes means channels, so what tells them apart is the depth of the items: the items
    of a single volume are its planes.
    """
    if isinstance(value, dict):
        return {t: nested_volume(frame) for t, frame in value.items()}

    if isinstance(value, (list, tuple)) and len(value) > 0 and all(np.ndim(plane) == 2 for plane in value):
        return np.stack([np.asarray(plane) for plane in value])

    return value


def rgb_volume_channels(value: Any) -> int:
    """Number of colour channels a volume carries per voxel, 0 if it is a scalar field.

    A trailing axis of 3 or 4 on an otherwise 3D array means the colour was measured - a
    photographic cryosection, an RGB-encoded NIfTI - so there is nothing for a colormap to
    map and the data goes to the GPU as colour.
    """
    if isinstance(value, dict):
        return max((rgb_volume_channels(frame) for frame in value.values()), default=0)

    shape = getattr(value, "shape", ())

    if len(shape) == 4 and shape[3] in (3, 4):
        return int(shape[3])

    return 0


def minmax(arr: np.ndarray) -> TypingList[float]:
    """Return the minimum and maximum finite value of an array.

    Parameters
    ----------
    arr : array_like
        Array of numbers. NaN and infinities are not values.

    Returns
    -------
    list
        Array of two numbers, NaN when the array holds no finite value.
    """
    # what a mask hides is no value either
    arr = arr.compressed() if isinstance(arr, np.ma.MaskedArray) else np.asarray(arr)

    if arr.size == 0:
        return [float("nan"), float("nan")]

    # fmin and fmax skip NaN silently; only an infinity needs the slower second look
    low, high = float(np.fmin.reduce(arr, axis=None)), float(np.fmax.reduce(arr, axis=None))

    if np.isinf(low) or np.isinf(high):
        return minmax(arr[np.isfinite(arr)])

    return [low, high]


def _frames_range(frames: Any) -> TypingList[float]:
    """[low, high] over the frames that hold a finite value, [0, 1] when none does."""
    ranges = [r for r in (minmax(frame) for frame in frames) if not np.isnan(r[0])]

    if not ranges:
        return [0.0, 1.0]

    return [min(r[0] for r in ranges), max(r[1] for r in ranges)]


def check_attribute_color_range(
        attribute: Union[np.ndarray, TypingDict[str, np.ndarray]],
        color_range: Union[TypingList[float], Tuple[float, ...], TypingDict[Any, TypingList[float]]] = (),
        channels: bool = False,
) -> Union[TypingList[float], TypingDict[Any, TypingList[float]]]:
    """Return color range versus provided attribute.

    Parameters
    ----------
    attribute : list or dict (for timeseries)
        Array of numbers.
    color_range : tuple or dict, optional
        Two numbers, or a time series of them as a dict of keyframes, by default ().
    channels : bool, optional
        Whether a list means one attribute per channel, by default False. Only volume_slice
        takes several channels; everywhere else a list is one attribute written out by hand,
        and reading it as channels returns a range per slice that no trait accepts.

    Returns
    -------
    tuple or dict
        Color range. A time series keeps its keys, and each keyframe is treated like a single
        color range.
    """

    if isinstance(color_range, dict) and color_range:
        return {
            t: check_attribute_color_range(attribute, frame, channels)
            for t, frame in color_range.items()
        }

    if color_range is None or isinstance(color_range, dict):
        color_range = []

    frames = list(attribute.values()) if isinstance(attribute, dict) else [attribute]

    # The range is per channel: the browser reads color_range[2 * i] and [2 * i + 1] for
    # channel i, so a two-element range over two channels would leave the second one reading
    # undefined and its uniforms NaN.
    if channels and frames and all(isinstance(frame, (list, tuple)) for frame in frames):
        frames_of_channel = list(zip(*frames))
    else:
        frames_of_channel = [frames]

    count = len(frames_of_channel)

    if len(color_range) == 2 * count and count > 0:
        color_range = [float(v) for v in color_range]
    elif len(color_range) == 2:
        # one range over several channels means the same range on each of them
        color_range = [float(v) for v in color_range] * count
    elif all(np.size(frame) == 0 for channel in frames_of_channel for frame in channel):
        return color_range
    else:
        color_range = [v for channel in frames_of_channel for v in _frames_range(channel)]

    for i in range(0, len(color_range), 2):
        if color_range[i] == color_range[i + 1]:
            # 1.0 is nothing to a large float32
            color_range[i + 1] += max(1.0, abs(color_range[i]) * 1e-6)

    return color_range


def map_colors(
        attribute: np.ndarray,
        color_map: Union[TypingList[TypingList[float]], np.ndarray],
        color_range: Union[TypingList[float], Tuple[float, ...]] = (),
) -> np.ndarray:
    """Return color mapping according to an attribute and a colormap.

    The attribute represents the data on which the colormap will be applied.
    The color range allows to constraint the colormap between two values.
    A NaN, which has no color of its own, gets the lowest one.

    Parameters
    ----------
    attribute : ndarray
        Array of numbers.
    color_map : array_like
        Array of numbers.
    color_range : tuple, optional
        Two numbers, by default ().

    Returns
    -------
    ndarray
        Color mapping.
    """
    if isinstance(color_range, dict) and color_range:
        raise ValueError("map_colors needs one color_range, not a time series")

    a_min, a_max = check_attribute_color_range(attribute, color_range)
    map_array = np.asarray(color_map)
    map_array = map_array.reshape((map_array.size // 4, 4))

    # normalizing attribute for range lookup
    span = a_max - a_min
    if span == 0:
        attribute = np.full(np.shape(attribute), 0.5, dtype=np.float64)
    else:
        attribute = (np.asarray(attribute, dtype=np.float64) - a_min) / span
        attribute = np.where(np.isnan(attribute), 0.0, attribute)

    # the renderer stretches the stop positions over the color range
    positions = map_array[:, 0].astype(np.float64)
    first, last = positions[0], positions[-1]
    if last != first:
        positions = (positions - first) / (last - first)

    red, green, blue = [
        np.array(
            255 * np.interp(attribute, xp=positions, fp=map_array[:, i + 1]),
            dtype=np.int32,
        )
        for i in range(3)
    ]

    return (red << 16) + (green << 8) + blue


def bounding_corners(
        bounds: Union[TypingList[float], np.ndarray], z_bounds: Tuple[float, float] = (0, 1)
) -> np.ndarray:
    """Return corner point coordinates for bounds array.

    `z_bounds` assigns Z points coordinates if bounds contains less than 5 items.

    Parameters
    ----------
    bounds : array_like
        Array of numbers.
    z_bounds : tuple, optional
        Two numbers, by default (0, 1).

    Returns
    -------
    ndarray
        Corner points coordinates.
    """
    # len(), not `or`: a numpy slice has no truth value and raises here
    z = bounds[4:] if len(bounds[4:]) > 0 else z_bounds

    return np.array(list(itertools.product(bounds[:2], bounds[2:4], z)))


def min_bounding_dimension(bounds: Union[TypingList[float], np.ndarray]) -> float:
    """Return the minimal dimension along axis in a bounds array.

    `bounds` must be of the form [min_x, max_x, min_y, max_y, min_z, max_z].

    Parameters
    ----------
    bounds : array_like
        Array of numbers.

    Returns
    -------
    number
        Minimum value of the array.
    """
    # the pairs are (min_x, max_x), (min_y, max_y), (min_z, max_z); zipping neighbours instead
    # measures max_x against min_y and reports 0 for any two axes that meet
    return min(abs(x1 - x0) for x0, x1 in zip(bounds[::2], bounds[1::2]))


def shape_validation(*dimensions):
    """Create a validator callback ensuring array shape.

    Returns
    -------
    function
        Shape validator function.

    Raises
    ------
    TraitError
        Expected an array of shape _ and got _.
    """

    def validator(trait, value):
        if np.shape(value) != dimensions:
            raise TraitError(
                "Expected an array of shape %s and got %s" % (dimensions, value.shape)
            )

        return value

    return validator


def sparse_voxels_validation():
    """Check sparse voxels for array shape and values.

    Returns
    -------
    function
        Sparse voxels validator function.

    Raises
    ------
    TraitError
        Expected an array of shape (N, 4) and got _.
    TraitError
        Voxel coordinates and values must be non-negative.
    """

    def validator(trait, value):
        if len(value.shape) != 2 or value.shape[1] != 4:
            raise TraitError(
                "Expected an array of shape (N, 4) and got %s" % (value.shape,)
            )

        if (np.asarray(value) < 0).any():
            raise TraitError("Voxel coordinates and values must be non-negative")

        return value

    return validator


def quad(w: float, h: float) -> Tuple[np.ndarray, np.ndarray]:
    """Return the vertices and indices of a `w` * `h` quadrilateral.

    Parameters
    ----------
    w : number
        Quadrilateral width.
    h : number
        Quadrilateral height.

    Returns
    -------
    tuple
        Array of vertices and indices.
    """
    w /= 2
    h /= 2

    vertices = np.array([-w, -h, -0, w, -h, 0, w, h, 0, -w, h, 0], dtype=np.float32)
    indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)

    return vertices, indices


def get_bounding_box(model_matrix, boundary=[-0.5, 0.5, -0.5, 0.5, -0.5, 0.5]):
    """Return the boundaries of a model matrix.

    Parameters
    ----------
    model_matrix : ndarray or dict
        4x4 transformation matrix, or a time series of them.
    boundary : list, optional
        Array of numbers, by default [-0.5, 0.5, -0.5, 0.5, -0.5, 0.5].
        Must be of the form [min_x, max_x, min_y, max_y, min_z, max_z].

    Returns
    -------
    ndarray
        Model matrix boundaries.
    """
    # Homogeneous coordinate 1: these are points, not directions, so the matrix's
    # translation column has to apply. All eight corners, because a rotation or a mirror
    # maps the min corner past the max one and a box with min > max drops out of get_auto_grid.
    corners = np.array([
        [boundary[i], boundary[2 + j], boundary[4 + k], 1.0]
        for i in (0, 1) for j in (0, 1) for k in (0, 1)
    ])

    transformed = np.concatenate([
        corners.dot(matrix.T)[:, 0:3] for matrix in _model_matrices(model_matrix)
    ])

    return np.dstack([
        np.nanmin(transformed, axis=0), np.nanmax(transformed, axis=0)
    ]).flatten()


def _model_matrices(model_matrix):
    """Every 4x4 matrix in `model_matrix`, whether it is one matrix or a time series of them."""
    frames = model_matrix.values() if isinstance(model_matrix, dict) else [model_matrix]

    return [np.asarray(matrix, dtype=np.float64).reshape(4, 4) for matrix in frames]


def get_bounding_box_points(arr, model_matrix, radius=0.0):
    """Return the minimum and maximum coordinates on x, y, z axes.

    Parameters
    ----------
    arr : ndarray
        Array of vertices [x, y, z].
    model_matrix : ndarray or dict
        4x4 transformation matrix, or a time series of them.
    radius : float, optional
        Room every point takes around itself, by default 0.0.

    Returns
    -------
    ndarray or None
        Array of numbers [min_x, max_x, min_y, max_y, min_z, max_z], or None when there is no
        finite point: nothing has no place in the scene's box.
    """
    d = _flatten_frames(arr)
    points = d[:d.shape[0] // 3 * 3].reshape(-1, 3)

    if points.shape[0] == 0:
        return None

    # a mask copies every point: only where the ends show that some are not finite
    ends = np.array([[column.min(), column.max()] for column in points.T])

    if not np.isfinite(ends).all():
        points = points[np.isfinite(points).all(axis=1)]

        if points.shape[0] == 0:
            return None

        ends = np.array([[column.min(), column.max()] for column in points.T])

    boundary = (ends + [-radius, radius]).flatten()

    return get_bounding_box(model_matrix, boundary)


def _flatten_frames(arr):
    """One flat array of coordinates, whether `arr` is an array or a time series of them."""
    if isinstance(arr, dict):
        frames = [np.asarray(v, dtype=np.float64).flatten() for v in arr.values()]

        return np.concatenate(frames) if frames else np.array([])

    return np.asarray(arr, dtype=np.float64).flatten()


def get_bounding_box_point(position, model_matrix=None, radius=0.0):
    """Return the boundaries of one or more 3D positions.

    Parameters
    ----------
    position : array_like
        One position, n positions, or a time series of either.
    model_matrix : ndarray, optional
        4x4 transformation matrix the renderer applies to the position, or a time series of them.
    radius : float, optional
        Room taken around each position, by default 0.0.

    Returns
    -------
    ndarray or None
        Array of numbers [min_x, max_x, min_y, max_y, min_z, max_z], or None for a position
        that is not three-dimensional (a 2D overlay has no place in the scene's box),
        or when no finite 3D positions remain.
    """
    d = _flatten_frames(position)

    if d.shape[0] == 0 or d.shape[0] % 3 != 0:
        return None

    points = d.reshape(-1, 3)
    points = points[np.isfinite(points).all(axis=1)]

    if points.shape[0] == 0:
        return None

    boundary = np.dstack([points.min(axis=0) - radius, points.max(axis=0) + radius]).flatten()

    if model_matrix is None:
        return boundary

    return get_bounding_box(model_matrix, boundary)


def unify_color_map(cm):
    cm[0::4] = (cm[0::4] - np.min(cm[0::4])) / (np.max(cm[0::4]) - np.min(cm[0::4]))
    return cm


def contour(data, bounds, values, clustering_factor=0):
    import pyvista

    bounds = np.asarray(bounds, dtype=np.float64)
    spacing = (bounds[1::2] - bounds[::2]) / np.array(data.shape[::-1])

    # bounds are the box the voxels fill, and a value sits in the middle of its voxel
    grid = pyvista.ImageData(
        dimensions=data.shape[::-1],
        spacing=spacing,
        origin=bounds[::2] + spacing / 2.0,
    )

    grid.point_data["values"] = data.flatten()
    mesh = grid.contour(values, grid.point_data["values"], method="flying_edges")

    # a level outside the data has no surface, and nothing has no normals
    if mesh.n_points == 0:
        return mesh

    mesh.compute_normals(inplace=True)

    if clustering_factor > 1:
        import pyacvd

        clus = pyacvd.Clustering(mesh)
        clus.cluster(mesh.n_points // clustering_factor)
        return clus.create_mesh()
    return mesh
