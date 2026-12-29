import uuid
import warnings
from typing import Any, Optional
from typing import Dict as TypingDict
from typing import List as TypingList

import ipywidgets as widgets
import numpy as np
from traitlets import Any as TraitAny
from traitlets import Bool, Dict, List, TraitError, Unicode, default, validate

from .._version import __version__ as version
from .._widget import K3DAnyWidget
from ..environments import load as load_environment
from ..helpers import Float, Int, environment_from_json, environment_to_json, json_to_array, to_plain
from ..objects import Drawable, ListOrArray, TimeSeries
from ..objects.base import check_planes


class PlotBase(K3DAnyWidget):
    _kind = Unicode("plot").tag(sync=True)
    _backend_version = Unicode(version).tag(sync=True)

    # readonly (specified at creation)
    antialias = Int(min=0, max=5).tag(sync=True)
    logarithmic_depth_buffer = Bool(True).tag(sync=True)
    # the GPU API; 'auto' takes WebGPU where the browser has it
    backend = Unicode("auto").tag(sync=True)
    height = Int().tag(sync=True)

    # readonly (not to be modified directly)
    object_ids = List(default_value=[]).tag(sync=True)

    # read-write
    camera_auto_fit = Bool(True).tag(sync=True)
    render_on_change = Bool(True).tag(sync=True)
    lighting = Float().tag(sync=True)
    fps = Float().tag(sync=True)
    minimum_fps = Float().tag(sync=True)
    grid_auto_fit = Bool(True).tag(sync=True)
    grid_visible = Bool(True).tag(sync=True)
    fps_meter = Bool(True).tag(sync=True)
    menu_visibility = Bool(True).tag(sync=True)
    screenshot_scale = Float().tag(sync=True)
    time = Float().tag(sync=True)
    _auto_play = Bool(False).tag(sync=True)
    # how often Python set the time and the camera; an answer of the page, [count, value], names
    # the one it follows
    _time_rev = Int(0).tag(sync=True)
    _camera_rev = Int(0).tag(sync=True)
    # and how often an observer corrected the page: its answer ends with the last one it has seen
    _time_fix = Int(0).tag(sync=True)
    _camera_fix = Int(0).tag(sync=True)
    _time_answer = List(default_value=[]).tag(sync=True)
    _camera_answer = List(default_value=[]).tag(sync=True)
    # what the views of one plot know each other by: every view gets a model object of its own
    _plot_id = Unicode(read_only=True).tag(sync=True)

    @default("_plot_id")
    def _default_plot_id(self):
        return uuid.uuid4().hex

    time_speed = Float().tag(sync=True)
    time_interpolation = Bool(True).tag(sync=True)
    grid = ListOrArray((-1, -1, -1, 1, 1, 1), minlen=6, maxlen=6).tag(sync=True)
    grid_color = Int().tag(sync=True)
    label_color = Int().tag(sync=True)
    background_color = Int().tag(sync=True)
    voxel_paint_color = Int().tag(sync=True)
    camera = ListOrArray(minlen=9, maxlen=9, empty_ok=True).tag(sync=True)
    camera_animation = TimeSeries(ListOrArray(default_value=[])).tag(sync=True)
    camera_no_rotate = Bool(False).tag(sync=True)
    camera_no_zoom = Bool(False).tag(sync=True)
    camera_no_pan = Bool(False).tag(sync=True)
    camera_rotate_speed = Float().tag(sync=True)
    camera_zoom_speed = Float().tag(sync=True)
    camera_pan_speed = Float().tag(sync=True)
    camera_damping_factor = Float().tag(sync=True)
    camera_up_axis = Unicode().tag(sync=True)
    clipping_planes = ListOrArray(empty_ok=True).tag(sync=True)
    slice_viewer_mask_object_ids = ListOrArray(empty_ok=True).tag(sync=True)
    slice_viewer_object_id = Int(-1).tag(sync=True)
    slice_viewer_direction = Unicode().tag(sync=True)
    colorbar_object_id = Int(-1).tag(sync=True)
    colorbar_scientific = Bool(False).tag(sync=True)
    rendering_steps = Int(1).tag(sync=True)
    screenshot = Unicode().tag(sync=True)
    snapshot = Unicode().tag(sync=True)
    snapshot_type = Unicode().tag(sync=True)
    gltf = Unicode().tag(sync=True)
    camera_fov = Float().tag(sync=True)
    name = Unicode(default_value=None, allow_none=True).tag(sync=True)
    axes = List(minlen=3, maxlen=3, default_value=["x", "y", "z"]).tag(sync=True)
    axes_helper = Float().tag(sync=True)
    axes_helper_colors = List(
        minlen=3, maxlen=3, default_value=[0xFF0000, 0x00FF00, 0x0000FF]
    ).tag(sync=True)
    mode = Unicode().tag(sync=True)
    depth_peels = Int().tag(sync=True)
    renderer = Unicode(default_value="simple").tag(sync=True)
    environment = TraitAny(default_value="neutral").tag(
        sync=True, to_json=environment_to_json, from_json=environment_from_json
    )

    @validate("clipping_planes")
    def _validate_clipping_planes(self, proposal):
        return check_planes("clipping_planes", proposal["value"])

    @validate("camera_fov")
    def _validate_camera_fov(self, proposal):
        if not 0.0 < proposal["value"] < 180.0:
            raise TraitError("camera_fov must be between 0 and 180 degrees")

        return proposal["value"]

    @validate("screenshot_scale")
    def _validate_screenshot_scale(self, proposal):
        if not proposal["value"] > 0.0:
            raise TraitError("screenshot_scale must be greater than 0")

        return proposal["value"]

    @validate("backend")
    def _validate_backend(self, proposal):
        if proposal["value"] not in ("auto", "webgpu", "webgl2"):
            raise TraitError("backend must be 'auto', 'webgpu' or 'webgl2'")

        return proposal["value"]

    @validate("renderer")
    def _validate_renderer(self, proposal):
        if proposal["value"] not in ("simple", "advanced", "cinematic"):
            raise TraitError(
                "renderer must be 'simple', 'advanced' or 'cinematic', got %r" % (proposal["value"],)
            )

        return proposal["value"]

    @validate("environment")
    def _resolve_environment(self, proposal):
        value = proposal["value"]
        # the resolved array loses the catalog name - remembered here so the wire
        # dict can carry it and the GUI shows the name instead of 'custom'
        self._environment_catalog_name = None
        # a snapshot round-trip carries the wire dict
        if isinstance(value, dict):
            self._environment_catalog_name = value.get("name")
            return json_to_array(value)
        # catalog names resolve to their arrays; procedural preset names pass through to JS
        if isinstance(value, str):
            catalog = load_environment(value)
            if catalog is not None:
                self._environment_catalog_name = value
                return catalog
        return value
    environment_rotation = Float(default_value=0.0).tag(sync=True)
    tone_mapping = Unicode(default_value="none").tag(sync=True)
    ao_radius = Float(default_value=0.07).tag(sync=True)
    ao_strength = Float(default_value=1.8).tag(sync=True)

    @validate("ao_radius")
    def _validate_ao_radius(self, proposal):
        value = float(proposal["value"])
        if not 0.0 < value <= 1.0:
            raise TraitError(
                "ao_radius is a fraction of the scene diagonal and must be in (0, 1], "
                "got %s" % value
            )
        return value

    @validate("ao_strength")
    def _validate_ao_strength(self, proposal):
        value = float(proposal["value"])
        if not 0.0 <= value <= 10.0:
            raise TraitError("ao_strength must be in [0, 10], got %s" % value)
        return value
    cinematic_samples = Int(default_value=64).tag(sync=True)
    cinematic_bounces = Int(default_value=6).tag(sync=True)

    @validate("cinematic_samples")
    def _validate_cinematic_samples(self, proposal):
        value = int(proposal["value"])
        # the ceiling only bounds the loop; offline renders want thousands
        if not 1 <= value <= 100000:
            raise TraitError("cinematic_samples must be in [1, 100000], got %s" % value)
        return value

    @validate("cinematic_bounces")
    def _validate_cinematic_bounces(self, proposal):
        value = int(proposal["value"])
        if not 1 <= value <= 32:
            raise TraitError("cinematic_bounces must be in [1, 32], got %s" % value)
        return value
    # None: fresh noise every accumulation. An int in [1, 2**31 - 1]: N samples are a pure
    # function of the scene. 0 is refused - see the validator below for why
    cinematic_seed = Int(default_value=None, allow_none=True).tag(sync=True)

    @validate("cinematic_seed")
    def _validate_cinematic_seed(self, proposal):
        value = proposal["value"]
        if value is None:
            return None
        value = int(value)
        # the offset generator is a 31-bit LCG; 0 is reserved so "unset" and "seeded" never blur
        if not 1 <= value <= 2**31 - 1:
            raise TraitError("cinematic_seed must be None or in [1, 2**31 - 1], got %s" % value)
        return value

    cinematic_glossy_filter = Float(default_value=0.25).tag(sync=True)

    @validate("cinematic_glossy_filter")
    def _validate_cinematic_glossy_filter(self, proposal):
        value = float(proposal["value"])
        if not 0.0 <= value <= 1.0:
            raise TraitError(
                "cinematic_glossy_filter must be in [0, 1], got %s" % value
            )
        return value
    cinematic_denoise = Float(default_value=0.0).tag(sync=True)

    @validate("cinematic_denoise")
    def _validate_cinematic_denoise(self, proposal):
        value = float(proposal["value"])
        if value < 0.0:
            raise TraitError("cinematic_denoise must be >= 0, got %s" % value)
        return value

    cinematic_bokeh_size = Float(default_value=0.0).tag(sync=True)

    @validate("cinematic_bokeh_size")
    def _validate_cinematic_bokeh_size(self, proposal):
        value = float(proposal["value"])
        if value < 0.0:
            raise TraitError("cinematic_bokeh_size must be >= 0, got %s" % value)
        return value

    cinematic_focus_distance = Float(default_value=0.0).tag(sync=True)

    @validate("cinematic_focus_distance")
    def _validate_cinematic_focus_distance(self, proposal):
        value = float(proposal["value"])
        if value < 0.0:
            raise TraitError("cinematic_focus_distance must be >= 0, got %s" % value)
        return value

    cinematic_aperture_blades = Int(default_value=0).tag(sync=True)

    @validate("cinematic_aperture_blades")
    def _validate_cinematic_aperture_blades(self, proposal):
        value = int(proposal["value"])
        if value != 0 and not 3 <= value <= 16:
            raise TraitError(
                "cinematic_aperture_blades must be 0 or in [3, 16], got %s" % value
            )
        return value

    camera_mode = Unicode().tag(sync=True)
    additional_js_code = Unicode().tag(sync=True)
    manipulate_mode = Unicode().tag(sync=True)
    hidden_object_ids = List(default_value=[]).tag(sync=True)
    custom_data = Dict(default_value=None, allow_none=True).tag(
        sync=True, to_json=lambda value, obj: to_plain(value), from_json=lambda value, obj: value
    )

    objects: TypingList[Drawable] = []
    # what the page answers, and the trait that counts how often Python set it
    _counters = {"time": "_time_rev", "camera": "_camera_rev"}
    # what the page is telling just now; its observers may set something else meanwhile
    _from_page = {}

    def set_state(self, sync_data):
        """State from the page. An answer older than what was last set here is let go."""
        sync_data = dict(sync_data)

        overtaken = []

        for key, counter in self._counters.items():
            answer = sync_data.pop("_%s_answer" % key, None)

            # a value that differs from its answer came later, from a widget linked in the page
            if answer and sync_data.get(key, answer[1]) == answer[1]:
                sync_data.pop(key, None)

                if answer[0] == getattr(self, counter):
                    sync_data[key] = answer[1]

                    if len(answer) > 2 and answer[2] is not None and answer[2] < getattr(self, "_%s_fix" % key):
                        overtaken.append(key)

        fixes = [getattr(self, "_%s_fix" % key) for key in overtaken]
        self._from_page = sync_data

        try:
            super().set_state(sync_data)
        finally:
            self._from_page = {}

        # it was on its way when an observer corrected the one before: the page shows the correction
        for name, fix in zip(overtaken, fixes):
            if fix == getattr(self, "_%s_fix" % name):
                self.send_state(name)

    def send_state(self, key=None):
        """The count goes with the value: an answer sent between the two would pass for a newer one."""
        if key:
            keys = {key} if isinstance(key, str) else set(key)
            key = keys | {"_%s_%s" % (name, count) for name in self._counters if name in keys
                          for count in ("rev", "fix")}

        super().send_state(key)

    @validate("time", "camera")
    def _count_set_here(self, proposal):
        name, value = proposal["trait"].name, proposal["value"]

        if name in self._from_page:
            # not counted: the rest of a drag, on its way already, is newer
            if not np.array_equal(self._from_page[name], value) \
                    and not np.array_equal(self._trait_values.get(name), value):
                self._trait_values["_%s_fix" % name] = getattr(self, "_%s_fix" % name) + 1
        else:
            self._trait_values[self._counters[name]] = getattr(self, self._counters[name]) + 1

            # no change here, but the page may have moved since
            if name in self._trait_values and np.array_equal(self._trait_values[name], value):
                self.send_state(name)

        return value

    def _handle_custom_msg(self, content, buffers):
        # the anywidget module lives under a blob: URL, so the HTML-snapshot button
        # cannot locate standalone.js by script path - the kernel serves it instead
        if content.get("msg_type") == "fetch_snapshot_source":
            import zlib
            from pathlib import Path

            source = (Path(__file__).parent.parent / "static" / "standalone.js").read_bytes()
            self.send({"msg_type": "snapshot_source"}, buffers=[zlib.compress(source, 9)])
        elif content.get("msg_type") == "fetch_objects":
            self._relay_send_state(content.get("ids", []))
        elif content.get("msg_type") == "object_change":
            self._relay_apply_change(buffers)
        elif content.get("msg_type") in ("click_callback", "hover_callback"):
            # a relayed frontend has no object comm: the browser addresses the plot and
            # names the object, whose own handler takes it from here
            target = content.get("K3DIdentifier")
            obj = next((o for o in self.objects if o.id == target), None)

            if obj is not None and hasattr(obj, "_handle_custom_msg"):
                obj._handle_custom_msg(content, buffers)
        else:
            super()._handle_custom_msg(content, buffers)

    # Colab-style frontends materialise widget models lazily, per output frame:
    # the plot model exists there, the object models never do (object_ids are
    # plain integers, not model references). The plot comm relays their state
    # instead, in the .k3d binary encoding (zlib over msgpack).

    def _relay_send_state(self, ids):
        import zlib

        import msgpack

        wanted = set(ids)
        state = {
            "objects": [o.get_binary() for o in self.objects if o.id in wanted],
            "chunkList": [
                c.get_binary() for c in getattr(self, "voxel_chunks", [])
            ],
        }

        self._relay_wire_observers()
        self.send(
            {"msg_type": "objects_state"},
            buffers=[zlib.compress(msgpack.packb(state, use_bin_type=True), 1)],
        )

    def _relay_wire_observers(self):
        if not hasattr(self, "_relay_observed"):
            self._relay_observed = set()
            self.observe(lambda change: self._relay_wire_observers(), "object_ids")

        for o in self.objects:
            if o.id not in self._relay_observed:
                self._relay_observed.add(o.id)
                o.observe(self._relay_forward)

    def _relay_forward(self, change):
        import zlib

        import msgpack

        from ..helpers import to_json

        obj = change.owner

        if change.name not in obj._synced_props or change.name in ("id", "type"):
            return

        patch = {
            "id": obj.id,
            "key": change.name,
            "value": to_json(change.name, change.new, obj, obj["compression_level"]),
        }
        self.send(
            {"msg_type": "object_patch"},
            buffers=[zlib.compress(msgpack.packb(patch, use_bin_type=True), 1)],
        )

    def _relay_apply_change(self, buffers):
        import zlib

        from .._widget import unpack
        from ..helpers import from_json

        patch = unpack(zlib.decompress(buffers[0]))
        obj = next((o for o in self.objects if o.id == patch["id"]), None)

        if obj is not None and patch["key"] in obj._synced_props:
            setattr(obj, patch["key"], from_json(patch["value"]))

    @property
    def auto_rendering(self) -> bool:
        """Deprecated alias of render_on_change."""
        warnings.warn(
            "auto_rendering was renamed to render_on_change in 3.0.0",
            DeprecationWarning,
            stacklevel=2,
        )

        return self.render_on_change

    @auto_rendering.setter
    def auto_rendering(self, value: bool) -> None:
        warnings.warn(
            "auto_rendering was renamed to render_on_change in 3.0.0",
            DeprecationWarning,
            stacklevel=2,
        )

        self.render_on_change = value

    def __init__(
            self,
            antialias: int = 3,
            logarithmic_depth_buffer: bool = True,
            backend: str = "auto",
            background_color: int = 0xFFFFFF,
            camera_auto_fit: bool = True,
            grid_auto_fit: bool = True,
            grid_visible: bool = True,
            height: int = 512,
            voxel_paint_color: int = 0,
            grid: tuple = (-1, -1, -1, 1, 1, 1),
            screenshot_scale: float = 2.0,
            lighting: float = 1.5,
            time: float = 0.0,
            time_speed: float = 1.0,
            time_interpolation: bool = True,
            fps_meter: bool = False,
            menu_visibility: bool = True,
            colorbar_object_id: int = -1,
            rendering_steps: int = 1,
            axes: TypingList[str] = None,
            camera_no_rotate: bool = False,
            camera_no_zoom: bool = False,
            camera_rotate_speed: float = 1.0,
            camera_zoom_speed: float = 1.2,
            camera_pan_speed: float = 0.3,
            camera_up_axis: str = "none",
            snapshot_type: str = "full",
            camera_no_pan: bool = False,
            camera_fov: float = 60.0,  # matches the k3d.plot() factory default
            camera_damping_factor: float = 0.0,
            axes_helper: float = 1.0,
            axes_helper_colors: TypingList[int] = None,
            name: Optional[str] = None,
            mode: str = "view",
            camera_mode: str = "trackball",
            manipulate_mode: str = "translate",
            render_on_change: bool = True,
            fps: float = 25.0,
            minimum_fps: float = -1,
            grid_color: int = 0xE6E6E6,
            label_color: int = 0x444444,
            custom_data: Optional[TypingDict[str, Any]] = None,
            slice_viewer_object_id: int = -1,
            slice_viewer_mask_object_ids: TypingList[int] = None,
            slice_viewer_direction: str = "z",
            depth_peels: int = 0,
            renderer: str = "simple",
            environment: str = "neutral",
            environment_rotation: float = 0.0,
            tone_mapping: str = "none",
            ao_radius: float = 0.07,
            ao_strength: float = 1.8,
            cinematic_samples: int = 64,
            cinematic_bounces: int = 6,
            additional_js_code: str = '',
            *args: Any,
            **kwargs: Any,
    ) -> None:
        # renamed in 3.0.0: the old name read like a render loop, which K3D has never had
        if "auto_rendering" in kwargs:
            warnings.warn(
                "auto_rendering was renamed to render_on_change in 3.0.0",
                DeprecationWarning,
                stacklevel=2,
            )

            render_on_change = kwargs.pop("auto_rendering")

        super().__init__(*args, **kwargs)

        if axes is None:
            axes = ["x", "y", "z"]
        if axes_helper_colors is None:
            axes_helper_colors = [0xFF0000, 0x00FF00, 0x0000FF]
        if slice_viewer_mask_object_ids is None:
            slice_viewer_mask_object_ids = []

        self.antialias = antialias
        self.logarithmic_depth_buffer = logarithmic_depth_buffer
        self.backend = backend
        self.camera_auto_fit = camera_auto_fit
        self.grid_auto_fit = grid_auto_fit
        self.fps_meter = fps_meter
        self.fps = fps
        self.minimum_fps = minimum_fps
        self.grid = grid
        self.grid_visible = grid_visible
        self.background_color = background_color
        self.grid_color = grid_color
        self.label_color = label_color
        self.voxel_paint_color = voxel_paint_color
        self.screenshot_scale = screenshot_scale
        self.height = height
        self.lighting = lighting
        self.time = time
        self.time_speed = time_speed
        self.time_interpolation = time_interpolation
        self.menu_visibility = menu_visibility
        self.colorbar_object_id = colorbar_object_id
        self.slice_viewer_object_id = slice_viewer_object_id
        self.slice_viewer_mask_object_ids = slice_viewer_mask_object_ids
        self.slice_viewer_direction = slice_viewer_direction
        self.rendering_steps = rendering_steps
        self.camera_no_rotate = camera_no_rotate
        self.camera_no_zoom = camera_no_zoom
        self.camera_no_pan = camera_no_pan

        # not on_msg(self._handle_custom_msg): the comm calls this method already, and
        # registering it again makes an unknown message recurse into it as a callback, with the
        # dispatcher's (widget, content, buffers) against a two-argument method
        self.camera_rotate_speed = camera_rotate_speed
        self.camera_zoom_speed = camera_zoom_speed
        self.camera_pan_speed = camera_pan_speed
        self.camera_damping_factor = camera_damping_factor
        self.camera_fov = camera_fov
        self.camera_up_axis = camera_up_axis
        self.axes = axes
        self.axes_helper = axes_helper
        self.axes_helper_colors = axes_helper_colors
        self.name = name
        self.mode = mode
        self.snapshot_type = snapshot_type
        self.camera_mode = camera_mode
        self.manipulate_mode = manipulate_mode
        self.render_on_change = render_on_change
        if "camera" not in kwargs:
            self.camera = []
        self.depth_peels = depth_peels
        self.renderer = renderer
        self.environment = environment
        self.environment_rotation = environment_rotation
        self.tone_mapping = tone_mapping
        self.ao_radius = ao_radius
        self.ao_strength = ao_strength
        self.cinematic_samples = cinematic_samples
        self.cinematic_bounces = cinematic_bounces
        self.custom_data = custom_data
        self.additional_js_code = additional_js_code

        self.object_ids = []
        self.objects = []
        if "hidden_object_ids" not in kwargs:
            self.hidden_object_ids = []

        self.outputs: TypingList[widgets.Output] = []
        # Populated by load_binary_snapshot. Initialised here so it can be read before any
        # load and so get_binary_snapshot can default to it.
        self.voxel_chunks: TypingList[Any] = []
