"""Base classes and utilities for K3D objects."""

from typing import Any as TypingAny
from typing import Dict as TypingDict

import numpy as np
from traitlets import Any, Bool, Dict, List, TraitError, Undefined, Unicode, Union, validate

from .._widget import K3DModelWidget
from ..helpers import Array, Int, array_serialization_wrap, callback_serialization_wrap, to_json

EPSILON = np.finfo(np.float32).eps

SHININESS_REMOVED = (
    "shininess was removed in 3.0.0 - use roughness and metalness instead. "
    "The equivalent is roughness = sqrt(2 / (shininess + 2)), e.g. the old default 50 -> 0.196."
)


# a colour left out: white next to another colour source, which it multiplies, else the default
NEUTRAL_COLOR = 0xFFFFFF
DEFAULT_COLOR = 0x0000FF


def has_data(value):
    """Whether a trait value carries anything - an array, bytes, or a dict of keyframes."""
    if value is None:
        return False
    if isinstance(value, (dict, bytes, bytearray, str)):
        return len(value) > 0
    return np.size(value) > 0


def automatic_color(sources):
    """The colour nobody chose: white next to a colour source, which it multiplies."""
    return NEUTRAL_COLOR if any(has_data(source) for source in sources) else DEFAULT_COLOR


def resolve_color(kwargs, sources, name="color"):
    """Fill in a colour left out; returns its name for _follow_color_sources, else None."""
    if kwargs.get(name, None) is not None:
        return None

    kwargs[name] = automatic_color(kwargs.get(source) for source in sources)

    return name


class TimeSeries(Union):
    """A trait, or a dict of keyframes of it.

    The dict comes first. Union takes the first branch that validates, and Array() validates a
    dict by coercing it into a 0-d object array - after which the value is neither a keyframe
    dictionary nor usable data, and get_time_series_times() sees nothing to animate.
    """

    def __init__(self, trait):
        self.value_traits = trait if isinstance(trait, list) else [trait]

        Union.__init__(self, [Dict(t) for t in self.value_traits] + self.value_traits)

    def default(self, obj=None):
        # Union reads its default off the first branch, which is now the keyframe dict: without
        # this every time series would start as {}, and a trait like visible would reach the
        # browser as an object instead of a boolean
        for trait in self.value_traits:
            value = trait.default(obj)

            if value is not Undefined:
                return value

        return super().default(obj)


class SingleOrList(Union):
    def __init__(self, trait):
        Union.__init__(self, [trait, List(trait)])


class ListOrSingle(Union):
    """A list of `trait`, or one bare `trait` - the mirror of SingleOrList.

    The order is the whole point. Union takes the first trait that validates, and Array()
    validates a list by coercing it into one dense array, so Array() first would swallow the
    list case. Unicode() has no such coercion, which is why SingleOrList can afford the
    opposite order and both classes have to exist.
    """

    def __init__(self, trait):
        Union.__init__(self, [List(trait), trait])


class ListOrArray(List):
    _cast_types = (tuple, np.ndarray)

    def __init__(self, *args, **kwargs):
        self._empty_ok = kwargs.pop("empty_ok", False)
        List.__init__(self, *args, **kwargs)

    def validate(self, obj, value):
        """Validate the value, handling None by converting to empty list."""
        if value is None:
            return []
        return super().validate(obj, value)

    def validate_elements(self, obj, value):
        if self._empty_ok and len(value) == 0:
            return list(value)
        return super().validate_elements(obj, value)


class VoxelChunk(K3DModelWidget):
    """Voxel chunk class for selective updating voxels."""

    _kind = Unicode("chunk").tag(sync=True)

    id = Int().tag(sync=True)
    voxels = Array(dtype=np.uint8).tag(sync=True, **array_serialization_wrap("voxels"))
    coord = Array(dtype=np.uint32).tag(sync=True, **array_serialization_wrap("coord"))
    # accepted and synced for compatibility with stored snapshots; nothing in the browser reads
    # it, so setting it has no effect on what is drawn
    multiple = Int().tag(sync=True)
    compression_level = Int().tag(sync=True)

    def push_data(self, field):
        # observers read change.owner and change.new - the relay in plot_base does - so a
        # notification without them raises inside whoever is listening
        self.notify_change({
            "name": field,
            "type": "change",
            "owner": self,
            "old": self[field],
            "new": self[field],
        })

    def __init__(self, **kwargs):
        self.id = id(self)
        super().__init__(**kwargs)

    def __getitem__(self, name):
        return getattr(self, name)

    def get_binary(self):
        obj = {}

        for k in self._synced_props:
            obj[k] = to_json(k, self[k], self, self["compression_level"])

        return obj


class Drawable(K3DModelWidget):
    """
    Base class for drawable objects and groups.
    """

    _kind = Unicode("object").tag(sync=True)

    id = Int().tag(sync=True)
    name = Unicode(default_value=None, allow_none=True).tag(sync=True)
    group = Unicode(default_value=None, allow_none=True).tag(sync=True)
    custom_data = Dict(default_value=None, allow_none=True).tag(
        sync=True, **array_serialization_wrap("custom_data")
    )
    visible = TimeSeries(Bool(True)).tag(sync=True)
    compression_level = Int().tag(sync=True)

    # Tombstone. Unknown constructor kwargs are silently swallowed by ipywidgets, so simply
    # deleting the trait would turn every existing shininess= call into a silent visual change.
    shininess = Any(default_value=None, allow_none=True)

    @validate("shininess")
    def _shininess_removed(self, proposal):
        # None passes - factories forward their tombstone parameter unconditionally
        if proposal["value"] is None:
            return
        raise TraitError(SHININESS_REMOVED)

    def __getitem__(self, name):
        return getattr(self, name)

    def __init__(self, **kwargs):
        self.id = id(self)

        super().__init__(**kwargs)

    def _follow_color_sources(self, names, sources):
        """Colours left out keep following the sources: one set later turns them white."""
        self._automatic_colors = {name for name in names if name is not None}
        self._color_sources = tuple(sources)
        self._updating_automatic_colors = False

        if self._automatic_colors:
            self.observe(self._color_chosen, names=sorted(self._automatic_colors))
            self.observe(self._color_source_changed, names=list(sources))

    def _color_chosen(self, change):
        # set by the user, it is theirs from then on
        if not self._updating_automatic_colors:
            self._automatic_colors.discard(change["name"])

    def _color_source_changed(self, change):
        color = automatic_color(getattr(self, source) for source in self._color_sources)

        self._updating_automatic_colors = True
        try:
            for name in self._automatic_colors:
                setattr(self, name, color)
        finally:
            self._updating_automatic_colors = False

    def __iter__(self):
        return (self,).__iter__()

    def __add__(self, other):
        return Group(self, other)

    def fetch_data(self, field):
        """Request updating the value of a field modified in browser.

        For data modified in the widget on the browser side, this triggers an asynchronous
        update of the value in the Python kernel.

        Only specific features require this mechanism, e.g. the in-browser editing of voxels.

        Arguments:
            field: `str`.
                The field name."""
        self.send({"msg_type": "fetch", "field": field})

    def push_data(self, field):
        """Request updating the value of a field modified in backend.

        For data modified in the backend side, this triggers an asynchronous
        update of the value in the browser widget.

        Only specific features require this mechanism, e.g. the in-browser editing of voxels.

        Arguments:
            field: `str`.
                The field name."""
        # observers read change.owner and change.new - the relay in plot_base does - so a
        # notification without them raises inside whoever is listening
        self.notify_change({
            "name": field,
            "type": "change",
            "owner": self,
            "old": self[field],
            "new": self[field],
        })

    def _ipython_display_(self, **kwargs):
        """Called when `IPython.display.display` is called on the widget."""
        import k3d

        plot = k3d.plot()
        plot += self
        plot.display()

    def clone(self):
        return clone_object(self)

    def get_binary(self):
        obj = {}

        for k in self._synced_props:
            obj[k] = to_json(k, self[k], self, self["compression_level"])

        return obj


class DrawableWithVoxelCallback(Drawable):
    """
    Base class for drawable with voxels callback handling
    """

    click_callback = None
    hover_callback = None

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.on_msg(self._handle_custom_msg)

    def _handle_custom_msg(self, content, buffers):
        if content.get("msg_type", "") == "click_callback" and self.click_callback is not None:
            self.click_callback(
                content["coord"]["x"], content["coord"]["y"], content["coord"]["z"]
            )

        if content.get("msg_type", "") == "hover_callback" and self.hover_callback is not None:
            self.hover_callback(
                content["coord"]["x"], content["coord"]["y"], content["coord"]["z"]
            )


class DrawableWithCallback(Drawable):
    """
    Base class for drawable with callback handling
    """

    click_callback = Any(default_value=None, allow_none=True).tag(
        sync=True, **callback_serialization_wrap("click_callback")
    )
    hover_callback = Any(default_value=None, allow_none=True).tag(
        sync=True, **callback_serialization_wrap("hover_callback")
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.on_msg(self._handle_custom_msg)

    def _handle_custom_msg(self, content, buffers):
        if content.get("msg_type", "") == "click_callback" and self.click_callback is not None:
            self.click_callback(content)

        if content.get("msg_type", "") == "hover_callback" and self.hover_callback is not None:
            self.hover_callback(content)


class Group(Drawable):
    """
    An aggregated group of Drawables, itself a Drawable.

    It can be inserted or removed from a Plot including all members. It has no properties of
    its own - setting one raises - except `model_matrix`: given to every member, or for a group
    read with k3d.glb / k3d.gltf, to the root of its node hierarchy (`transform`).
    """

    __objs = None
    __root = None
    __sealed = False

    def __init__(self, *args, transform=None):
        self.__objs = tuple(
            self.__assert_drawable(drawable)
            for drawables in args
            for drawable in drawables
        )
        self.__root = transform

        super().__init__()

        self.__sealed = True

    def __iter__(self):
        return self.__objs.__iter__()

    def __len__(self):
        return len(self.__objs)

    def __getitem__(self, key):
        if isinstance(key, str):
            # Drawable reads traits by name through here; any other name picks a member
            if self.has_trait(key):
                return getattr(self, key)
            for obj in self.__objs:
                if obj.name == key:
                    return obj
            raise KeyError(key)

        return self.__objs[key]

    @property
    def transform(self):
        """The Transform at the root of a hierarchy read from a file, None otherwise."""
        return self.__root

    def __setattr__(self, key, value):
        if key == "model_matrix":
            if self.__root is not None:
                self.__root.custom_matrix = value
            else:
                for d in self:
                    d.model_matrix = value
            return

        # traitlets internals, and the constructor before the group is sealed
        if key.startswith("_") or not self.__sealed:
            super().__setattr__(key, value)
            return

        if key == "transform" or key in self.trait_names(sync=True) or not hasattr(self, key):
            raise AttributeError(
                "a Group has no property %r - it is only a collection of objects; set it on "
                "each of them: for obj in group: obj.%s = ..." % (key, key)
            )

        super().__setattr__(key, value)

    @staticmethod
    def __assert_drawable(arg):
        if not isinstance(arg, Drawable):
            raise TypeError("a Group holds Drawables, not %s" % type(arg).__name__)

        return arg


def clone_object(obj: TypingAny) -> TypingAny:
    """Clone an existing object.

    Parameters
    ----------
    obj : object
        The object to clone.

    Returns
    -------
    object
        A new instance of the same object type with copied attributes.
    """
    param: TypingDict[str, TypingAny] = {}

    for k, _v in obj.traits().items():
        if k in obj._synced_props and k not in ["id", "type"]:
            param[k] = obj[k]

    return type(obj)(**param)
