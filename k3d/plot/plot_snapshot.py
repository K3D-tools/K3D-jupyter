import base64
import re
import uuid
import warnings
from functools import wraps
from typing import Any, Callable, Generator, List, Optional
from typing import Dict as TypingDict

from .._version import __version__ as version
from ..helpers import environment_to_json, screenshot_encoding, to_plain
from ..objects import create_object
from ..objects.utils import object_attributes, without_series_marks

# Snapshot key -> trait name. One mapping used for both saving and restoring, so the JS-facing
# key names cannot drift apart from the Python side.
_PLOT_PARAMS = (
    ("cameraAutoFit", "camera_auto_fit"),
    ("viewMode", "mode"),
    ("menuVisibility", "menu_visibility"),
    ("gridAutoFit", "grid_auto_fit"),
    ("gridVisible", "grid_visible"),
    ("grid", "grid"),
    ("gridColor", "grid_color"),
    ("labelColor", "label_color"),
    ("antialias", "antialias"),
    ("logarithmicDepthBuffer", "logarithmic_depth_buffer"),
    ("backend", "backend"),
    ("screenshotScale", "screenshot_scale"),
    ("clearColor", "background_color"),
    ("clippingPlanes", "clipping_planes"),
    ("lighting", "lighting"),
    ("time", "time"),
    ("timeSpeed", "time_speed"),
    ("timeInterpolation", "time_interpolation"),
    ("fpsMeter", "fps_meter"),
    ("cameraMode", "camera_mode"),
    ("depthPeels", "depth_peels"),
    ("renderer", "renderer"),
    ("environment", "environment"),
    ("environmentRotation", "environment_rotation"),
    ("toneMapping", "tone_mapping"),
    ("colorbarObjectId", "colorbar_object_id"),
    ("sliceViewerObjectId", "slice_viewer_object_id"),
    ("sliceViewerMaskObjectIds", "slice_viewer_mask_object_ids"),
    ("sliceViewerDirection", "slice_viewer_direction"),
    ("hiddenObjectIds", "hidden_object_ids"),
    ("axes", "axes"),
    ("camera", "camera"),
    ("cameraNoRotate", "camera_no_rotate"),
    ("cameraNoZoom", "camera_no_zoom"),
    ("cameraNoPan", "camera_no_pan"),
    ("cameraRotateSpeed", "camera_rotate_speed"),
    ("cameraZoomSpeed", "camera_zoom_speed"),
    ("cameraPanSpeed", "camera_pan_speed"),
    ("cameraDampingFactor", "camera_damping_factor"),
    ("cameraUpAxis", "camera_up_axis"),
    ("name", "name"),
    ("height", "height"),
    ("cameraFov", "camera_fov"),
    ("axesHelper", "axes_helper"),
    ("axesHelperColors", "axes_helper_colors"),
    ("aoRadius", "ao_radius"),
    ("aoStrength", "ao_strength"),
    ("cinematicSamples", "cinematic_samples"),
    ("cinematicBounces", "cinematic_bounces"),
    ("cinematicGlossyFilter", "cinematic_glossy_filter"),
    ("cinematicSeed", "cinematic_seed"),
    ("cinematicDenoise", "cinematic_denoise"),
    ("cinematicBokehSize", "cinematic_bokeh_size"),
    ("cinematicFocusDistance", "cinematic_focus_distance"),
    ("cinematicApertureBlades", "cinematic_aperture_blades"),
    ("renderingSteps", "rendering_steps"),
    ("cameraAnimation", "camera_animation"),
    ("customData", "custom_data"),
    ("fps", "fps"),
    ("minimumFps", "minimum_fps"),
    ("additionalJsCode", "additional_js_code"),
    ("voxelPaintColor", "voxel_paint_color"),
    ("renderOnChange", "render_on_change"),
    ("manipulateMode", "manipulate_mode"),
    ("colorbarScientific", "colorbar_scientific"),
    ("snapshotType", "snapshot_type"),
)


def _inline_script(code: str) -> str:
    """JavaScript as it can stand inside <script>, where the HTML parser reads it first."""
    # "<!--" followed by "<script" would keep the element open past its own closing tag
    return re.sub(r"<(?=/script|!--[\s\S]*<script)", r"\\x3C", code, flags=re.IGNORECASE)


class PlotSnapshotMixin:
    def _feed(
            self,
            generator: Generator[Any, Any, None],
            trait: str,
            decode: Callable[[str], Any],
            finished: Callable[[], None] = lambda: None,
    ) -> None:
        """Run the generator, sending it each new value of `trait`, until it ends or raises.

        What the page could not make is raised inside the generator, at its `yield`, as a
        RuntimeError: caught there, the generator goes on.
        """
        self._failure_listeners = getattr(self, "_failure_listeners", {})
        waiting = self._failure_listeners.setdefault(trait, [])

        def step(value: Any, error: Optional[Exception] = None) -> None:
            ended = True

            try:
                if error is None:
                    generator.send(value)
                else:
                    generator.throw(error)
                ended = False
            except StopIteration:
                pass
            finally:
                if ended:
                    self.unobserve(send_new_value, trait)
                    waiting.remove(fail)
                    finished()

        def send_new_value(change: Any) -> None:
            step(decode(change.new))

        def fail(error: Exception) -> None:
            step(None, error)

        self.observe(send_new_value, trait)
        waiting.append(fail)
        step(None)

    def fetch_screenshot(
            self, only_canvas: bool = False, format: Optional[str] = None, quality: Optional[float] = None
    ) -> None:
        """Request creating a screenshot on the JS side and saving it in self.screenshot

        The result is a string of the image file in base64 encoding. format is "png" (the
        default), "webp" or "jpeg"; quality is 0..1 for WebP and JPEG, or None for the
        browser's default. Inside a :meth:`yield_screenshots` generator, a format or quality
        left out here is the one given to the decorator.

        A browser that cannot encode the format sends a PNG instead and says so in its
        console; :func:`k3d.helpers.image_format` tells which one arrived.

        This function requires a round-trip of websocket messages. The result will
        be available after the current cell finishes execution.

        A page that cannot make the image says so: a RuntimeWarning then, and a RuntimeError
        at the `yield` of a :meth:`yield_screenshots` generator waiting for it.

        .. versionchanged:: 3.3.1
           format and quality.

        Parameters
        ----------
        only_canvas : bool, optional
            Leave out what is drawn over the canvas: labels, texts and the colour legend.
            Default is False.
        format : str, optional
            "png", "webp" or "jpeg". Default is None: PNG, or what the decorator chose.
        quality : float, optional
            0..1 for WebP and JPEG. Default is None: the browser's default.
        """
        default_format, default_quality = getattr(self, "_screenshot_encoding", ("png", None))

        if format is None:
            format = default_format
            if quality is None:
                quality = default_quality

        mime, quality = screenshot_encoding(format, quality)

        self._ask("fetch_screenshot", "screenshot", only_canvas=only_canvas, mime=mime, quality=quality)

    def yield_screenshots(
            self,
            generator_function: Optional[Callable[[], Generator[bytes, None, None]]] = None,
            *,
            format: str = "png",
            quality: Optional[float] = None,
    ) -> Any:
        """Decorator for a generator function receiving screenshots via yield.

        Use it bare, ``@plot.yield_screenshots``, for PNG, or with arguments,
        ``@plot.yield_screenshots(format="webp", quality=0.95)``, to make every
        :meth:`fetch_screenshot` the generator calls without its own format use those.

        .. versionchanged:: 3.3.1
           format and quality.

        Parameters
        ----------
        generator_function : callable, optional
            A generator function that calls :meth:`fetch_screenshot` and then yields to receive
            the image as `bytes`. Left out when the decorator is used with arguments.
        format : str, optional
            "png", "webp" or "jpeg". Default is "png".
        quality : float, optional
            0..1 for WebP and JPEG. Default is None: the browser's default.
        """
        # checked now, so a bad pair fails at the decorator rather than at the first frame;
        # stored as written, for fetch_screenshot to validate again the same way
        screenshot_encoding(format, quality)
        chosen = (format, quality)

        def decorate(function: Callable[[], Generator[bytes, None, None]]) -> Callable[[], None]:
            @wraps(function)
            def inner() -> None:
                def reset() -> None:
                    self._screenshot_encoding = ("png", None)

                self._screenshot_encoding = chosen
                self._feed(function(), "screenshot", base64.b64decode, reset)

            return inner

        if generator_function is not None:
            return decorate(generator_function)

        return decorate

    def fetch_snapshot(self, compression_level: int = 9) -> None:
        """Request creating a HTML snapshot on the JS side and saving it in self.snapshot

        The result is a string: a HTML document with this plot embedded.
        This function requires a round-trip of websocket messages. The result will
        be available after the current cell finishes execution.

        Parameters
        ----------
        compression_level : int, optional
            Level of zlib compression of the embedded data, 0 to 9. Default is 9.
        """
        self._ask("fetch_snapshot", "snapshot", compression_level=compression_level)

    def yield_snapshots(
            self, generator_function: Callable[[], Generator[str, None, None]]
    ) -> Callable[[], None]:
        """Decorator for a generator function receiving snapshots via yield.

        The generator receives the HTML document as a `str`: unlike screenshots, the frontend
        stores this trait as raw HTML (js/src/k3d.js sets it from getHTMLSnapshot), so there is
        nothing to base64-decode.

        Parameters
        ----------
        generator_function : callable
            A generator function that calls :meth:`fetch_snapshot` and then yields to receive it.
        """

        @wraps(generator_function)
        def inner() -> None:
            self._feed(generator_function(), "snapshot", str)

        return inner

    def fetch_gltf(self) -> None:
        """Request exporting the scene on the JS side and saving it in self.gltf

        The result is a string of a binary glTF (.glb) file in base64 encoding.
        This function requires a round-trip of websocket messages. The result will
        be available after the current cell finishes execution.

        glTF describes triangles and PBR materials, so an object whose shape only exists while
        its shader runs cannot be handed over, and is left out rather than exported as the proxy
        geometry that shader consumes - a volume would otherwise arrive as a plain cube.

        Exported: mesh, surface, stl, marching_cubes, voxels, sparse_voxels, voxels_group,
        texture built from an image, points with shader='mesh', line and lines with
        shader='mesh' (tubes) or shader='simple' (glTF line primitives), and the arrowheads of
        vectors and vector_field.

        Left out: volume, mip, volume_slice, texture built from an attribute, points with
        shader '3d', 'dot' or 'flat', line and lines with shader='thick', text, text2d, label,
        texture_text, and the shafts of vectors and vector_field. Switching a points or lines
        object to shader='mesh' is enough to bring it into the export.

        The grid, axes, lights and color legend are not part of the model and never exported.

        .. versionchanged:: 3.4.0
            The model stands upright in the file: glTF is y up, and K3D's z up used to be written as it is.
        """
        self._ask("fetch_gltf", "gltf")

    def yield_gltfs(
            self, generator_function: Callable[[], Generator[bytes, None, None]]
    ) -> Callable[[], None]:
        """Decorator for a generator function receiving glTF exports via yield.

        The generator receives the .glb file as `bytes`, ready to be written to disk.

        Parameters
        ----------
        generator_function : callable
            A generator function that calls :meth:`fetch_gltf` and then yields to receive it.
        """

        @wraps(generator_function)
        def inner() -> None:
            self._feed(generator_function(), "gltf", base64.b64decode)

        return inner

    def get_binary_snapshot(
            self, compression_level: int = 9, voxel_chunks: Optional[List[Any]] = None
    ) -> bytes:
        """Serialise the plot - its objects, its settings and the k3d version - to bytes.

        The result is zlib-compressed msgpack: what `get_snapshot` embeds in the HTML, what a
        pickled plot stores, and what `load_binary_snapshot` reads back.

        Parameters
        ----------
        compression_level : int, optional
            Level of zlib compression, 0 to 9. Default is 9.
        voxel_chunks : list, optional
            Voxel chunks to store with the plot. Default is None: the plot's own `voxel_chunks`,
            if it has any.
        """
        import zlib

        import msgpack

        if voxel_chunks is None:
            voxel_chunks = getattr(self, "voxel_chunks", [])
        snapshot = self.get_binary_snapshot_objects(voxel_chunks)
        snapshot["plot"] = self.get_plot_params()
        snapshot["version"] = version
        data = msgpack.packb(snapshot, use_bin_type=True)
        return zlib.compress(data, compression_level)

    def load_binary_snapshot(self, data: bytes) -> tuple:
        """Apply the bytes of `get_binary_snapshot` to this plot: settings are set, objects added.

        Returns the decoded snapshot and the list of voxel chunks it carried.

        Parameters
        ----------
        data : bytes
            What `get_binary_snapshot` returned, or the content of a .k3d file.
        """
        import zlib

        import msgpack

        # the browser packs a typed array as an extension type, whose data are the plain bytes
        data = msgpack.unpackb(zlib.decompress(data), strict_map_key=False, ext_hook=lambda code, raw: raw)
        chunks = []
        if "plot" in data:
            self.set_plot_params(data["plot"])
        if "objects" in data:
            for o in data["objects"]:
                cls, attributes = object_attributes(o)
                known = next((mine for mine in self.objects if mine.id == attributes.get("id")), None)

                # the snapshot of this very plot: its objects go back to what they were
                if isinstance(known, cls):
                    with known.hold_trait_notifications():
                        for name, value in attributes.items():
                            if name != "id":
                                setattr(known, name, value)
                else:
                    self += create_object(o)
        if "chunkList" in data:
            # a dict by id when the browser wrote it
            listed = data["chunkList"]
            chunks = [create_object(o, True) for o in (listed.values() if isinstance(listed, dict) else listed)]
            loaded = {chunk.id for chunk in chunks}
            self.voxel_chunks = [chunk for chunk in self.voxel_chunks if chunk.id not in loaded] + chunks
        return data, chunks

    def get_binary_snapshot_objects(
            self, voxel_chunks: Optional[List[Any]] = None
    ) -> TypingDict[str, List[Any]]:
        """The plot's objects, and the given voxel chunks, in their binary wire form.

        Parameters
        ----------
        voxel_chunks : list, optional
            Voxel chunks to include. Default is None: none.
        """
        if voxel_chunks is None:
            voxel_chunks = []
        snapshot = {"objects": [], "chunkList": []}
        for name, drawables in [("objects", self.objects), ("chunkList", voxel_chunks)]:
            for o in drawables:
                snapshot[name].append(o.get_binary())
        return snapshot

    def get_snapshot(
            self,
            compression_level: int = 9,
            voxel_chunks: Optional[List[Any]] = None,
            additional_js_code: str = "",
    ) -> str:
        """Produce on the Python side a HTML document with the current plot embedded.

        Parameters
        ----------
        compression_level : int, optional
            Level of zlib compression of the embedded data, 0 to 9. Default is 9.
        voxel_chunks : list, optional
            Voxel chunks to store with the plot. Default is None: the plot's own `voxel_chunks`,
            if it has any.
        additional_js_code : str, optional
            JavaScript run in the document once the plot is loaded, after the plot's own
            `additional_js_code`. Default is an empty string.
        """
        import datetime
        import os
        import zlib

        if voxel_chunks is None:
            voxel_chunks = getattr(self, "voxel_chunks", [])
        dir_path = os.path.dirname(os.path.realpath(__file__)) + '/../'

        def read_static(name):
            with open(os.path.join(dir_path, "static", name), encoding="utf-8") as f:
                return f.read()

        data = self.get_binary_snapshot(compression_level, voxel_chunks)
        if self.snapshot_type == "full":
            template = read_static("snapshot_standalone.txt")
            template = template.replace(
                "[K3D_SOURCE]",
                base64.b64encode(
                    zlib.compress(read_static("standalone.js").encode(), compression_level)
                ).decode("utf-8"),
            )
            template = template.replace("[REQUIRE_JS]", read_static("require.js"))
            template = template.replace("[FFLATE_JS]", read_static("fflate.js"))
        else:
            if self.snapshot_type == "online":
                template_file = "snapshot_online.txt"
            elif self.snapshot_type == "inline":
                template_file = "snapshot_inline.txt"
            else:
                raise Exception("Unknown snapshot_type")
            template = read_static(template_file)
            # k3d's own version, not _view_module_version: since 3.0.0 Plot is an AnyWidget and
            # that trait carries anywidget's range, so the unpkg URL came out as k3d@~0.9.*
            template = template.replace("[VERSION]", version)
            template = template.replace("[HEIGHT]", str(self.height))
            template = template.replace("[ID]", str(uuid.uuid4().int))
        # the title of every template carries it, and an unsubstituted placeholder is what a
        # viewer saw in its tab
        template = template.replace(
            "[TIMESTAMP]",
            datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        )
        template = template.replace("[DATA]", base64.b64encode(data).decode("utf-8"))
        return template.replace("[ADDITIONAL]",
                                    _inline_script(self.additional_js_code + '\n' + additional_js_code))

    def save_html(self, path: str, **kwargs: Any) -> None:
        """Write the plot as a stand-alone HTML file: the viewer and the data in one document.

        Needs no browser and no notebook. `plot.snapshot_type` decides where the viewer comes
        from, as in :meth:`get_snapshot`, whose arguments this takes.

        .. versionadded:: 3.4.2

        Parameters
        ----------
        path : str
            The file to write.
        """
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.get_snapshot(**kwargs))

    def save_png(
            self,
            path: str,
            width: int = 1280,
            height: int = 720,
            only_canvas: bool = False,
            gpu: bool = False,
            timeout: Optional[float] = None,
    ) -> None:
        """Render the plot in a headless browser and write the image as a PNG file.

        For a script, a terminal or CI, where no notebook draws the plot. It starts a
        `k3d.headless` session with Chrome, takes one screenshot and closes the session, so
        every call pays for a browser start: for a sequence of frames keep one
        :class:`k3d.headless.k3d_remote` open instead. Needs ``pip install "k3d[headless]"``
        and Chrome or Chromium on the machine.

        .. versionadded:: 3.4.2

        Parameters
        ----------
        path : str
            The file to write.
        width : int, optional
            Width of the browser window in pixels. Default is 1280.
        height : int, optional
            Height of the browser window in pixels. Default is 720.
            The image is the window times `plot.screenshot_scale`, which is 2 by default.
        only_canvas : bool, optional
            Leave out what is drawn over the canvas: labels, texts and the colour legend.
            Default is False.
        gpu : bool, optional
            Render on the machine's GPU instead of in software. Default is False, which
            works everywhere and is slow for `cinematic`.
        timeout : float, optional
            Seconds to wait for the image, its rendering included. Default is None: as long
            as it needs.
        """
        try:
            from ..headless import get_headless_driver, k3d_remote
        except ImportError as error:
            raise ImportError(
                'save_png needs a headless browser session: pip install "k3d[headless]" '
                "(missing: %s)" % error.name
            ) from error

        driver = get_headless_driver(gpu=gpu)

        try:
            session = k3d_remote(self, driver, width=width, height=height, port=0)
        except Exception:
            # a session that never started owns nothing, so the browser is closed here
            driver.quit()
            raise

        try:
            session.sync(hold_until_refreshed=True)
            image = session.get_screenshot(only_canvas, timeout=timeout)
        finally:
            session.close()

        with open(path, "wb") as f:
            f.write(image)

    def get_plot_params(self) -> dict:
        """Plot settings in the wire format shared with the JS side.

        Values are normalised to plain Python so they can be msgpack-packed directly.
        """
        params = {}
        for key, trait in _PLOT_PARAMS:
            value = getattr(self, trait)
            if key == "environment" and not isinstance(value, str):
                # a user map goes as a typed array, not a nested list
                params[key] = environment_to_json(value, self)
            else:
                params[key] = to_plain(value)
        return params

    def set_plot_params(self, params: TypingDict[str, Any]) -> None:
        """Apply settings produced by get_plot_params. Unknown keys are ignored."""
        by_key = dict(_PLOT_PARAMS)
        # Snapshots written by older versions carry the snake_case spelling of timeSpeed.
        by_key.setdefault("time_speed", "time_speed")

        for key, value in params.items():
            trait = by_key.get(key)
            if trait is not None:
                if value is None and not self.traits()[trait].allow_none:
                    continue  # older browsers wrote null for what was never set
                if trait == "custom_data":
                    value = without_series_marks(value)
                elif isinstance(value, dict):
                    value = {k: v for k, v in value.items() if k != "timeSeries"}  # a mark of the browser's
                elif trait == "renderer" and value not in ("simple", "advanced", "cinematic"):
                    # a snapshot of another version: the page falls back the same way
                    warnings.warn('unknown renderer "%s" in the snapshot, using "simple"' % value, stacklevel=2)
                    value = "simple"
                setattr(self, trait, value)
