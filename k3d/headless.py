import atexit
import copy
import hashlib
import logging
import os
import threading
import time
from base64 import b64decode

import msgpack
import numpy as np
from deepcomparer import deep_compare
from flask import Flask, request, send_from_directory
from werkzeug import Response
from werkzeug.serving import WSGIRequestHandler, make_server

from .helpers import screenshot_encoding, to_json

# Nothing here narrates its own success. A notebook calls sync() once per frame of an animation,
# and a breadcrumb per call buries whatever the cell was asked to show; the same argument that
# silenced werkzeug's request log applies to our own. Warnings and errors stay at their level
# and are never suppressed. Raise this logger to DEBUG to get all of it back:
#
#     logging.getLogger('k3d.headless').setLevel(logging.DEBUG)
logger = logging.getLogger(__name__)
if not logger.hasHandlers():
    handler = logging.StreamHandler()
    formatter = logging.Formatter(
        "[%(asctime)s] %(levelname)s in %(module)s: %(message)s"
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


class _QuietRequestHandler(WSGIRequestHandler):
    """Serves without narrating.

    The page polls /ping every few seconds for as long as the session is open - it is how it
    notices that the Python side went away - and werkzeug logs every request it answers. In a
    notebook that buries whatever the cell was actually asked to show. Raise this module's
    logger to DEBUG to get the request log back; errors are never suppressed, they go through
    log_error.
    """

    def log_request(self, code="-", size="-"):
        if logger.isEnabledFor(logging.DEBUG):
            super().log_request(code, size)


# logging.basicConfig(filename='test.log', level=logging.DEBUG)

def _property_changed(current, synced, object_id, name):
    """Whether a synced property was edited.

    Arrays compare elementwise, everything else through deep_compare. Reaching for .any()
    first and catching the failure logged two warnings per scalar property per sync.
    """
    if isinstance(current, np.ndarray) and isinstance(synced, np.ndarray):
        if current.shape != synced.shape:
            return True

        try:
            return bool((current != synced).any())
        except Exception as e:
            logger.warning(
                f"Array comparison failed for object {object_id} property {name}: {e}"
            )

            return True

    if isinstance(current, np.ndarray) or isinstance(synced, np.ndarray):
        return True

    try:
        return not deep_compare(current, synced)
    except Exception as e:
        logger.warning(
            f"Comparison failed for object {object_id} property {name}: {e}"
        )

        return True


# One lane per 64-bit word up to this many; past that words this far apart share a lane.
_CHECKSUM_LANES = 1 << 20


class _ArrayFingerprint:
    """An ndarray property as the last sync left it, in a few dozen bytes.

    Bytes, not values, so two answers differ from the elementwise != this replaces: nan
    equals itself, and -0.0 does not equal 0.0. Both resolve to the browser already holding
    the bytes it would be sent.

    The digest sums the buffer in lanes rather than hashing it whole, because hashing is
    compute bound and a reduction is not. Up to 8 MB every word gets a lane of its own and
    the comparison is exact; above that a lane collects the words 8 MB apart, so moving a
    value to another position within its own lane is the one edit this cannot see. Changing
    any value always shows, and neighbours are in different lanes.
    """

    __slots__ = ("shape", "dtype", "digest")

    def __init__(self, shape, dtype, digest):
        self.shape = shape
        self.dtype = dtype
        self.digest = digest

    def __eq__(self, other):
        return (
                isinstance(other, _ArrayFingerprint)
                and self.shape == other.shape
                and self.dtype == other.dtype
                and self.digest == other.digest
        )

    __hash__ = None


def _array_fingerprint(array):
    """Fingerprint of `array`, or None when it is not a plain contiguous buffer."""
    try:
        raw = np.frombuffer(memoryview(array).cast("B"), dtype=np.uint8)
    except (BufferError, NotImplementedError, TypeError, ValueError):
        return None  # object dtype, or a strided view - the caller falls back to deepcopy

    split = raw.size - raw.size % 8
    words = raw[:split].view(np.uint64)
    digest = hashlib.blake2b(digest_size=16)

    if words.size:
        lanes = min(_CHECKSUM_LANES, words.size)
        covered = words.size // lanes * lanes
        digest.update(words[:covered].reshape(-1, lanes).sum(axis=0, dtype=np.uint64))
        digest.update(words[covered:])

    digest.update(raw[split:])

    return _ArrayFingerprint(array.shape, str(array.dtype), digest.digest())


class _Handler:
    """Marker for a callable trait: the wire only carries whether a handler is attached."""

    __slots__ = ()

    def __eq__(self, other):
        return isinstance(other, _Handler)

    __hash__ = None


class _Snapshot:
    """A dict or list snapshot whose arrays were replaced by fingerprints.

    Time series traits are dicts of frames, so the array is not always the property itself.
    """

    __slots__ = ("kind", "value")

    def __init__(self, kind, value):
        self.kind = kind
        self.value = value


def _param_snapshot(value):
    """What a plot parameter is compared against next time.

    environment goes out as a typed array, and array_to_json hands over a memoryview of the
    user's own buffer: the stored value would follow an in-place edit and never look changed.
    """
    if isinstance(value, dict) and isinstance(value.get("data"), memoryview):
        return {
            k: _array_fingerprint(np.frombuffer(v.cast("B"), dtype=np.uint8))
            if isinstance(v, memoryview) else v
            for k, v in value.items()
        }

    return value


def _holds_array(value, depth=0):
    if isinstance(value, np.ndarray):
        return True

    if depth == 4:
        return False

    if isinstance(value, dict):
        return any(_holds_array(v, depth + 1) for v in value.values())

    if isinstance(value, (list, tuple)):
        return any(_holds_array(v, depth + 1) for v in value)

    return False


def _snapshot(value):
    """What the next sync diffs against - deepcopy wherever a fingerprint will not do."""
    # a bound method would drag its owner - and anything unpicklable it holds - through deepcopy
    if callable(value):
        return _Handler()

    if isinstance(value, np.ndarray):
        fingerprint = _array_fingerprint(value)

        return copy.deepcopy(value) if fingerprint is None else fingerprint

    if isinstance(value, dict) and _holds_array(value):
        return _Snapshot(dict, {k: _snapshot(v) for k, v in value.items()})

    if isinstance(value, (list, tuple)) and _holds_array(value):
        return _Snapshot(type(value), [_snapshot(v) for v in value])

    return copy.deepcopy(value)


def _snapshot_changed(current, snapshot, object_id, name):
    """_property_changed against a snapshot that may hold fingerprints instead of values."""
    if isinstance(snapshot, _Handler):
        return not callable(current)

    if isinstance(snapshot, _ArrayFingerprint):
        if not isinstance(current, np.ndarray):
            return True

        fresh = _array_fingerprint(current)

        return fresh is None or fresh != snapshot

    if isinstance(snapshot, _Snapshot):
        if type(current) is not snapshot.kind:
            return True

        if snapshot.kind is dict:
            return current.keys() != snapshot.value.keys() or any(
                _snapshot_changed(current[k], snapshot.value[k], object_id, name)
                for k in snapshot.value
            )

        return len(current) != len(snapshot.value) or any(
            _snapshot_changed(c, s, object_id, name)
            for c, s in zip(current, snapshot.value)
        )

    return _property_changed(current, snapshot, object_id, name)


def _resync(current, snapshot, object_id, name):
    """Whether the property changed, and the snapshot the next sync should diff against.

    An unchanged property keeps the snapshot it already has, rather than building another.
    """
    if isinstance(snapshot, _ArrayFingerprint) and isinstance(current, np.ndarray):
        fresh = _array_fingerprint(current)

        if fresh is not None:
            return fresh != snapshot, fresh

        return True, copy.deepcopy(current)

    if _snapshot_changed(current, snapshot, object_id, name):
        return True, _snapshot(current)

    return False, snapshot


class _SyncState:
    """What the browser was last told, and the diff that brings it up to date.

    Outside the Flask route so a test can drive it - and time it - without a browser.
    """

    def __init__(self, plot):
        self.plot = plot
        self.synced_plot = dict.fromkeys(plot.get_plot_params().keys())
        self.synced_objects = {}
        self.synced_chunks = {}

    def diff(self):
        current_plot_params = self.plot.get_plot_params()
        comparable = {k: _param_snapshot(v) for k, v in current_plot_params.items()}
        plot_diff = {
            k: current_plot_params[k]
            for k in current_plot_params
            if comparable[k] != self.synced_plot[k]
               and k != "minimumFps"
        }
        objects_diff = {}
        synced_objects = {}

        for o in self.plot.objects:
            if o.id not in self.synced_objects:
                objects_diff[o.id] = {
                    k: to_json(k, o[k], o)
                    for k in o._synced_props
                }
                synced_objects[o.id] = {k: _snapshot(o[k]) for k in o._synced_props}

                continue

            previous = self.synced_objects[o.id]
            snapshot = {}

            for p in o._synced_props:
                if p.startswith("_"):
                    snapshot[p] = _snapshot(o[p])

                    continue

                if p == "voxels_group":
                    sync, snapshot[p] = True, _snapshot(o[p])
                else:
                    sync, snapshot[p] = _resync(o[p], previous[p], o.id, p)

                if sync:
                    if o.id not in objects_diff:
                        objects_diff[o.id] = {"id": o.id, "type": o.type}
                    objects_diff[o.id][p] = to_json(p, o[p], o)

            synced_objects[o.id] = snapshot

        for k in self.synced_objects:
            if k not in self.plot.object_ids:
                objects_diff[k] = None  # to remove from plot

        self.synced_objects = synced_objects
        self.synced_plot = comparable

        return {
            "plot_diff": plot_diff,
            "objects_diff": objects_diff,
            "chunks_diff": self._chunks_diff(),
        }

    def _chunks_diff(self):
        """The voxel chunks of the plot the browser does not hold as they are now."""
        chunks = []
        synced = {}

        for chunk in self.plot.voxel_chunks:
            previous = self.synced_chunks.get(chunk.id)
            synced[chunk.id] = {k: _snapshot(chunk[k]) for k in chunk._synced_props}

            if previous is None or any(
                    _snapshot_changed(chunk[k], previous[k], chunk.id, k) for k in previous
            ):
                chunks.append(chunk.get_binary())

        self.synced_chunks = synced

        return chunks


DEFAULT_STARTUP_TIMEOUT = 60.0
DEFAULT_REFRESH_TIMEOUT = 120.0


def _browser_errors(driver):
    """Best-effort JS console errors, to explain a timeout instead of just reporting one."""
    try:
        entries = driver.get_log("browser")
    except Exception:
        return ""  # not supported by every driver (e.g. Firefox)

    messages = [
        e.get("message", "") for e in entries if e.get("level") in ("SEVERE", "ERROR")
    ]
    if not messages:
        return ""

    return " Browser console errors: " + " | ".join(messages[-5:])


class k3d_remote:
    def __init__(
            self,
            k3d_plot,
            driver,
            width=1280,
            height=720,
            port=8080,
            startup_timeout=DEFAULT_STARTUP_TIMEOUT,
            refresh_timeout=DEFAULT_REFRESH_TIMEOUT,
    ):

        driver.set_window_size(width, height)

        self.browser = driver
        self.k3d_plot = k3d_plot
        self.refresh_timeout = refresh_timeout
        # settled on first use by _memory_is_precise; fixed for the browser's life
        self._precise_memory = None

        self.api = Flask(__name__)

        self.server = make_server(
            "localhost", port, self.api, request_handler=_QuietRequestHandler
        )

        # port=0 asks the OS for a free one, which is the only way two of these can coexist
        self.port = self.server.server_port

        self.thread = threading.Thread(
            target=lambda: self.server.serve_forever(), daemon=True
        )
        self.thread.daemon = True
        self.thread.start()

        self._sync = _SyncState(k3d_plot)
        self._synced = False

        @self.api.route("/<path:path>")
        def static_file(path):
            root_dir = self.k3d_plot.get_static_path()
            return send_from_directory(root_dir, path)

        # filled by the /screenshot route on the server thread
        self._screenshot = None
        self._screenshot_ready = threading.Event()
        self._screenshot_id = 0

        @self.api.route("/screenshot", methods=["POST"])
        def screenshot():
            # an image that arrives after its call timed out is not the next call's image
            if request.args.get("id") != str(self._screenshot_id):
                return Response("stale", status=410)

            # not through execute_script: its return values are never released
            self._screenshot = request.get_data()
            self._screenshot_ready.set()

            return Response(":)")

        @self.api.route("/ping")
        def ping():
            return Response(":)")

        @self.api.route("/", methods=["POST"])
        def generate():
            try:
                diff = self._sync.diff()
                logger.debug("Generated plot diff and objects diff for sync.")
                return Response(
                    msgpack.packb(diff, use_bin_type=True),
                    mimetype="application/octet-stream",
                )
            except Exception as e:
                logger.error(f"Error in generate route: {e}")
                raise

        # the renderer is built before the first sync, so the backend travels in the page URL
        backend = getattr(k3d_plot, "backend", "auto")
        query = "" if backend == "auto" else "?backend=" + backend
        deadline = time.monotonic() + startup_timeout
        while not self.browser.execute_script(
                "return typeof(window.headlessK3D) !== 'undefined'"
        ):
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "window.headlessK3D was not defined within %g s - headless.html "
                    "failed to load or the bundle raised.%s"
                    % (startup_timeout, _browser_errors(self.browser))
                )
            time.sleep(1)
            self.browser.get(url="http://localhost:" + str(self.port) + "/headless.html" + query)

        self.browser.execute_script(f"window.init({width}, {height});")

        atexit.register(self.close)

    def sync(self, hold_until_refreshed=False):
        """Send the page what changed in the plot since the last sync.

        Parameters
        ----------
        hold_until_refreshed : bool, optional
            Return only when the page has drawn the new state. Default is False.
        """
        # Check if k3dRefresh exists and run only then. Probe up to 5 times before exception.
        for _ in range(5):
            if self.browser.execute_script("return typeof(k3dRefresh) !== 'undefined'"):
                self.browser.execute_script("k3dRefresh()")
                logger.debug("k3dRefresh executed in browser.")
                break
            time.sleep(0.2)
        else:
            logger.error("k3dRefresh is not defined in the browser after 5 attempts.")
            raise RuntimeError(
                "k3dRefresh is not defined in the browser after 5 attempts."
            )

        self._synced = True

        if hold_until_refreshed:
            self._wait_until_refreshed()

    def _wait_until_refreshed(self):
        deadline = time.monotonic() + self.refresh_timeout
        while not self.browser.execute_script("return window.refreshed"):
            if time.monotonic() > deadline:
                raise TimeoutError(
                    "window.refreshed was not set within %g s - the render never "
                    "completed.%s"
                    % (self.refresh_timeout, _browser_errors(self.browser))
                )
            time.sleep(0.1)

    def _ensure_plot(self):
        """The page builds its plot of the first sync: whatever asks for it sooner starts that."""
        if self.browser.execute_script("return typeof(K3DInstance) !== 'undefined' && Boolean(K3DInstance)"):
            return

        if self._synced:
            self._wait_until_refreshed()
        else:
            self.sync(hold_until_refreshed=True)

    def get_memory(self, collect=True):
        """The page's JS heap in megabytes, or None where the browser does not report it.

        `precise` and `collected` say whether the numbers can be trusted: without
        --enable-precise-memory-info Chrome answers with a frozen constant, and without
        --js-flags=--expose-gc the reading carries the last frame's garbage. Pass both through
        get_headless_driver(extra_args=...). used against total is the fragmentation signal.

        Parameters
        ----------
        collect : bool, optional
            Collect garbage before reading, where the browser exposes gc. Default is True.
        """
        result = self.browser.execute_script(
            """
            var collect = arguments[0];
            var gc = typeof window.gc === 'function';

            if (collect && gc) { window.gc(); window.gc(); }

            if (!performance.memory) { return null; }

            return [performance.memory.usedJSHeapSize,
                    performance.memory.totalJSHeapSize,
                    performance.memory.jsHeapSizeLimit,
                    gc];
            """,
            bool(collect),
        )

        if result is None:
            return None

        used, total, limit, has_gc = result
        mb = 1024.0 * 1024.0

        return {
            "used_mb": used / mb,
            "total_mb": total / mb,
            "limit_mb": limit / mb,
            "collected": bool(collect and has_gc),
            "precise": self._memory_is_precise(),
        }

    def _memory_is_precise(self, probe_mb=24):
        """Whether usedJSHeapSize follows what the page allocates.

        Tested, not guessed: the quantised answer is a fixed 10000000 bytes, which no property of
        the number reveals. The probe chunk is released before returning.
        """
        if self._precise_memory is None:
            self._precise_memory = bool(self.browser.execute_script(
                """
                var mb = arguments[0];

                if (!performance.memory) { return false; }

                var before = performance.memory.usedJSHeapSize;
                var probe = new Uint8Array(mb * 1048576);

                // touched, or the pages are never committed and the reading would not move even
                // where the counter is honest
                for (var i = 0; i < probe.length; i += 4096) { probe[i] = 1; }

                var after = performance.memory.usedJSHeapSize;

                probe = null;

                return (after - before) > (mb * 1048576) * 0.6;
                """,
                probe_mb,
            ))

        return self._precise_memory

    def get_gl_info(self):
        """What the browser is actually rendering with.

        A container that loses its GPU passthrough falls back to software rendering without
        failing, and every timing taken there is meaningless while every image still looks
        right. Returns None when the page has no plot yet.
        """
        return self.browser.execute_script(
            "return typeof K3DInstance !== 'undefined' && K3DInstance "
            "? K3DInstance.glInfo : null;"
        )

    def get_gpu_info(self):
        """The backend ('webgpu' or 'webgl2'), the adapter and its limits, or None before the GPU is up.

        WebGPU falls back to the WebGL2 backend of the same renderer without failing, so a run
        that expected WebGPU checks gpuInfo['backend'] rather than trusting the browser flags.
        """
        return self.browser.execute_script(
            "return typeof K3DInstance !== 'undefined' && K3DInstance "
            "? (K3DInstance.gpuInfo || null) : null;"
        )

    def get_browser_screenshot(self):
        return self.browser.get_screenshot_as_png()

    def camera_reset(self, factor=1.5):
        """Fit the camera to the scene, as `Plot.camera_reset` does.

        Parameters
        ----------
        factor : float, optional
            Distance of the camera in radii of the scene's bounding sphere, before the field of
            view is taken into account. Default is 1.5.
        """
        self._ensure_plot()
        self.browser.execute_script("K3DInstance.resetCamera(%f)" % factor)
        # refresh dom elements
        self.browser.execute_script("K3DInstance.refreshGrid()")
        self.browser.execute_script("K3DInstance.dispatch(K3DInstance.events.RENDERED)")

    def shadow_map_update(self, volume, direction=None):
        """Volume.shadow_map_update() for a plot without a widget: shadow='on_demand' anew.

        Parameters
        ----------
        volume : Volume
            A volume of this plot.
        direction : array_like, optional
            Where the light goes; away from the camera when left out."""
        self.sync(hold_until_refreshed=True)
        self.browser.execute_script(
            "const o = K3DInstance.getObjectById(arguments[0]);"
            "if (o && o.refreshLightMap) { o.refreshLightMap(arguments[1]); K3DInstance.render(); }",
            volume.id, None if direction is None else [float(v) for v in direction])

    def get_screenshot(self, only_canvas=False, timeout=None, format="png", quality=None):
        """The rendered image as encoded bytes, posted back over this session's own HTTP server.

        format is "png" (the default), "webp" or "jpeg"; quality is 0..1 for WebP and JPEG, or
        None for the browser's default. A 4K WebP at quality 0.95 is a few MB against 15-25 MB
        of PNG, which matters for thousands of video frames.

        Not returned from execute_script: every value that crosses that boundary stays in the
        page's heap for the life of the browser, and no CDP call releases it. At 4K that is about
        10 MB a frame, so a few hundred frames reach the tab's heap limit. toBlob keeps the image
        off the JS heap entirely and skips base64 both ways.

        .. versionchanged:: 3.3.1
           format and quality.

        Parameters
        ----------
        only_canvas : bool, optional
            Leave out what is drawn over the canvas: labels, texts and the colour legend.
            Default is False.
        timeout : float, optional
            Seconds to wait for the image, its rendering included. Default is None: the
            rendering takes as long as it needs, which for a path-traced frame can be many
            minutes. A TimeoutError does not stop the page: it finishes the frame, and the
            next screenshot starts after it.
        format : str, optional
            "png", "webp" or "jpeg". Default is "png".
        quality : float, optional
            0..1 for WebP and JPEG. Default is None: the browser's default.
        """
        mime, quality = screenshot_encoding(format, quality)
        self._ensure_plot()

        # no deadline unless asked for: a path-traced frame renders for minutes
        deadline = None if timeout is None else time.monotonic() + timeout

        self._screenshot = None
        self._screenshot_ready.clear()
        self._screenshot_id += 1

        # started, not awaited: a script that waits for the frame cannot be given a deadline
        self.browser.execute_script(
            """
        var onlyCanvas = arguments[0], mime = arguments[1], quality = arguments[2], id = arguments[3];
        var shot = { id: id, state: 'pending' };

        function run() {
            return K3DInstance.getScreenshot(K3DInstance.parameters.screenshotScale, onlyCanvas, mime === 'image/jpeg')
                .then(function (canvas) {
                    return new Promise(function (resolve, reject) {
                        canvas.toBlob(function (blob) {
                            if (!blob) { reject(new Error('canvas produced no blob')); return; }
                            // a browser that cannot encode the format quietly hands back a PNG
                            if (blob.type !== mime) {
                                reject(new Error('this browser cannot encode ' + mime + ' (got ' + blob.type + ')'));
                                return;
                            }

                            var req = new XMLHttpRequest();

                            req.open('POST', '/screenshot?id=' + id, true);
                            req.onload = function () { resolve(req.status); };
                            req.onerror = function () { reject(new Error('screenshot POST failed')); };
                            req.send(blob);
                        }, mime, quality === null ? undefined : quality);
                    });
                });
        }

        window.k3dScreenshot = shot;
        // a frame still being rendered for a call that gave up is finished first
        window.k3dScreenshotChain = (window.k3dScreenshotChain || Promise.resolve()).then(run).then(
            function (status) { shot.state = status === 200 ? 'done' : 'HTTP ' + status; },
            function (error) { shot.state = 'error: ' + (error && error.message ? error.message : error); }
        );
        """,
            bool(only_canvas),
            mime,
            quality,
            self._screenshot_id,
        )

        state = "pending"

        while state == "pending":
            if deadline is not None and time.monotonic() > deadline:
                raise TimeoutError(
                    "the screenshot was not rendered within %g s.%s"
                    % (timeout, _browser_errors(self.browser))
                )

            time.sleep(0.02)
            state = self.browser.execute_script(
                "return window.k3dScreenshot.id === arguments[0] ? window.k3dScreenshot.state : 'pending'",
                self._screenshot_id,
            )

        if state.startswith("HTTP"):
            raise RuntimeError("the page could not post its screenshot (%s)" % state)

        if state != "done":
            raise RuntimeError("the page could not make its screenshot (%s)" % state)

        # the body lands on the server thread, so it can arrive after the script resolves
        left = self.refresh_timeout if deadline is None else deadline - time.monotonic()

        if not self._screenshot_ready.wait(max(left, 5)):
            raise TimeoutError(
                "the screenshot was rendered but never arrived over the HTTP channel"
            )

        return self._screenshot

    def get_gltf(self):
        """Return the scene geometry as a binary glTF (.glb).

        See Plot.fetch_gltf for what a glTF can and cannot carry over from a K3D scene.
        """
        gltf = self.browser.execute_script(
            """
        return K3DInstance.getGLTF().then(function (glb) {
            var bytes = new Uint8Array(glb);
            var chunks = [];

            // one apply() over the whole buffer overflows the argument stack on real meshes
            for (var i = 0; i < bytes.length; i += 8192) {
                chunks.push(String.fromCharCode.apply(null, bytes.subarray(i, i + 8192)));
            }

            return btoa(chunks.join(''));
        });
        """
        )

        return b64decode(gltf)

    def close(self):
        # registered, it would keep the plot and its data to the end of the process
        atexit.unregister(self.close)

        if self.server is not None:
            self.server.shutdown()
            self.server = None

        if self.browser is not None:
            # quit(), not close(): close() only closes the current window and would leave the
            # WebDriver session and the chromedriver/browser processes behind.
            self.browser.quit()
            self.browser = None


def _relax_timeouts(driver):
    """A script that awaits a promise (a sync, a glTF export) can block for many minutes.
    Both limits are raised: the 120 s HTTP timeout is the effective bound, since a promise
    returned from execute_script is not an async script and the script timeout never fires."""
    driver.set_script_timeout(3600)

    client_config = getattr(driver.command_executor, "_client_config", None)

    if client_config is not None:
        client_config.timeout = 3600

    return driver


def get_headless_driver(no_headless=False, gpu=False, extra_args=None):
    """A Chrome driver for a headless plot.

    extra_args go to the browser verbatim after the defaults, for switches the library should not
    choose for everyone - "--enable-precise-memory-info", "--js-flags=--expose-gc".

    Parameters
    ----------
    no_headless : bool, optional
        Open a visible browser window. Default is False.
    gpu : bool, optional
        Draw on the machine's GPU instead of the software renderer. Default is False.
    extra_args : list of str, optional
        Further command line switches for the browser. Default is None.
    """
    from selenium import webdriver

    options = webdriver.ChromeOptions()

    options.add_argument("--no-sandbox")

    if not no_headless:
        if gpu:
            options.add_argument("--headless=new")
            options.add_argument("--ignore-gpu-blocklist")
            options.add_argument("--enable-webgl")
        else:
            options.add_argument("--headless")
            options.add_argument("--enable-unsafe-swiftshader")

        # the renderer is WebGPU, which headless Chrome leaves off
        options.add_argument("--enable-unsafe-webgpu")
        # Tint's bounds check on every buffer and texture access costs 13% of the path tracer's
        # time on SwiftShader, but without it some kernel reads out of bounds at a budget of one
        # or two samples and takes the GPU process down (reproduced on a bare mesh, with the medium
        # hooks off; not located yet). K3D_DAWN_ROBUSTNESS=0 drops the check for measurements
        if os.environ.get("K3D_DAWN_ROBUSTNESS") == "0":
            options.add_argument("--enable-dawn-features=disable_robustness")

    for arg in extra_args or []:
        options.add_argument(arg)

    return _relax_timeouts(webdriver.Chrome(options=options))


def get_headless_firefox_driver(no_headless=False):
    """A Firefox driver for a headless plot.

    Parameters
    ----------
    no_headless : bool, optional
        Open a visible browser window. Default is False.
    """
    from selenium import webdriver

    options = webdriver.FirefoxOptions()

    options.add_argument("--no-sandbox")

    if not no_headless:
        options.add_argument("--headless")
        options.add_argument("--enable-unsafe-swiftshader")

    return _relax_timeouts(webdriver.Firefox(options=options))
