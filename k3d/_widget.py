"""anywidget base class shared by every K3D widget."""

import pathlib
import warnings

import anywidget
import msgpack
from traitlets import List, Unicode, default

_STATIC = pathlib.Path(__file__).parent / "static"

# ipywidgets/anywidget infrastructure traits (layout, tabbable, tooltip, ...) are
# transport machinery - they must not leak into scene state, snapshots or diffs
_BASE_TRAITS = set(anywidget.AnyWidget.class_trait_names())

# _esm rides in the synced state of EVERY widget instance, and K3D creates a widget
# per scene object - so objects and chunks carry this stub instead of the full module.
# It queues the model until the plot's widget.mjs loads and adopts the queue.
_MODEL_STUB = """
export default {
    initialize({ model }) {
        const REG = globalThis.__k3dWidgets = globalThis.__k3dWidgets || {};

        REG.pending = REG.pending || [];

        if (REG.adopt) {
            return REG.adopt(model);
        }

        const entry = { model, cancelled: false, adopted: false, cleanup: null };

        REG.pending.push(entry);

        return () => {
            entry.cancelled = true;
            if (entry.cleanup) {
                entry.cleanup();
            }
        };
    },
    render() {},
};
"""


_MODULE = _STATIC / "widget.mjs"

# Chunks of the module, served the same way for the same reason: the module runs from a blob
# URL, where nothing next to it has a resolvable URL. A fixed set - the front end must not be
# able to name any file it likes.
_ASSETS = {"k3d-bvh-worker.mjs", "rt_hdr_alb_nrm.tza", "rt_hdr.tza"}

# _esm rides in the synced state of every instance, so the ~5 MB module is fetched from the
# kernel on demand and cached on globalThis: once per page, not once per plot.
_LOADER = """
const KEY = '__k3dWidgetModule';
const PATIENCE = 1500;

function fetchModule() {
    const waiting = [];
    let timer = null;
    let wait = PATIENCE;
    let settle;
    const module = new Promise((resolve, reject) => { settle = { resolve, reject }; });

    function onMessage(msg, buffers) {
        if (!msg || msg.msg_type !== 'widget_module' || !settle) {
            return;
        }

        const { resolve, reject } = settle;
        const buffer = buffers[0];
        const bytes = buffer instanceof Uint8Array
            ? buffer : new Uint8Array(buffer.buffer || buffer);
        const url = URL.createObjectURL(new Blob([bytes], { type: 'text/javascript' }));

        settle = null;
        clearTimeout(timer);

        import(url).then((loaded) => {
            URL.revokeObjectURL(url);
            resolve(loaded.default);
        }, reject);
    }

    // the newest first: a model restored from a saved notebook has no kernel to answer it
    function askNext() {
        const model = waiting.pop();

        if (!settle || !model) {
            return;
        }

        clearTimeout(timer);
        timer = setTimeout(askNext, wait);
        wait *= 2;

        try {
            model.send({ msg_type: 'fetch_widget_module' });
        } catch (error) {
            askNext();
        }
    }

    module.ask = (model) => {
        if (!settle) {
            return;
        }

        model.on('msg:custom', onMessage);
        waiting.push(model);

        if (timer === null) {
            askNext();
        } else {
            wait = PATIENCE;
            clearTimeout(timer);
            timer = setTimeout(askNext, wait);
        }
    };

    return module;
}

function load(model) {
    if (!globalThis[KEY]) {
        const module = fetchModule();

        globalThis[KEY] = module;
        // one failed fetch must not leave every later widget on the page holding it
        module.catch(() => { delete globalThis[KEY]; });
    }

    if (globalThis[KEY].ask) {
        globalThis[KEY].ask(model);
    }

    return globalThis[KEY];
}

// Synchronous on purpose: anywidget gets a real cleanup function rather than a promise, and
// the module's own hooks still run in order, both waiting on the same promise.
function defer(hook) {
    return function (ctx) {
        let cleanup = null;
        let cancelled = false;
        let note = null;

        // a busy kernel answers later, a notebook opened from its saved state has none to answer
        const waiting = setTimeout(() => {
            if (!cancelled && ctx.el) {
                note = document.createElement('div');
                note.textContent = 'K3D is waiting for the kernel, which holds the viewer. '
                    + 'If this notebook was just opened, run the cell again.';
                ctx.el.appendChild(note);
            }
        }, 5000);

        load(ctx.model).then((module) => {
            clearTimeout(waiting);

            if (note) {
                note.remove();
            }

            if (!cancelled) {
                cleanup = module[hook](ctx);
            }
        }, (error) => {
            clearTimeout(waiting);
            console.error('K3D: the widget module could not be loaded', error);
        });

        return () => {
            cancelled = true;
            clearTimeout(waiting);

            if (typeof cleanup === 'function') {
                cleanup();
            }
        };
    };
}

export default { initialize: defer('initialize'), render: defer('render') };
"""


def unpack(data):
    """What the page packed: its codec marks a typed array, and the bytes of one are all K3D reads."""
    return msgpack.unpackb(data, strict_map_key=False, ext_hook=lambda code, content: content)


class K3DAnyWidget(anywidget.AnyWidget):
    """One shared front-end module for all K3D widgets; the JS side dispatches on _kind.

    _synced_props lets the front end enumerate the synced traits - the anywidget model
    has no key listing, and the object/chunk widgets mirror their whole state into the
    scene on every change.
    """

    _esm = _LOADER

    def _ask(self, msg_type, trait, **content):
        """Ask the page for the value of a trait; the first answer to the request is taken."""
        self._requests = getattr(self, "_requests", 0) + 1
        self._open_requests = getattr(self, "_open_requests", {})
        self._open_requests[self._requests] = trait
        self.send({"msg_type": msg_type, "request": self._requests, **content})

    def _receive_answer(self, content, buffers):
        """One part of an answer of the page: too long a message would not pass the server."""
        key, request = content["key"], content.get("request")
        requests = getattr(self, "_open_requests", {})

        if key not in self._synced_props or (request is not None and requests.get(request) != key):
            return

        answers = self._answers = getattr(self, "_answers", {})
        source = (key, request, content["sender"])
        parts = answers.setdefault(source, [])
        parts.append(bytes(buffers[0]) if buffers else content["part"])

        if len(parts) < content["count"]:
            return

        # what other pages have sent to the same question goes too
        for other in [other for other in answers if other[:2] == source[:2]]:
            del answers[other]

        requests.pop(request, None)

        if isinstance(parts[0], bytes):
            value = unpack(b"".join(parts))
        else:
            value = "".join(parts)

            # an equal value would tell no one that it came; base64 and HTML ignore the newline
            if value == getattr(self, key):
                value += "\n"

        self.set_state({key: value})

    def _receive_failure(self, content):
        """The page could not answer: whoever waits for the trait hears why, and the request is closed."""
        key, request = content.get("key"), content.get("request")
        requests = getattr(self, "_open_requests", {})

        # like an answer: the first one to a request is taken, from whichever page
        if requests.get(request) != key:
            return

        del requests[request]

        for other in [other for other in getattr(self, "_answers", {}) if other[:2] == (key, request)]:
            del self._answers[other]

        error = RuntimeError("K3D: the page could not make the %s: %s" % (key, content.get("error")))
        waiting = list(getattr(self, "_failure_listeners", {}).get(key, []))

        if not waiting:
            # nobody to raise it in: this runs between cells
            warnings.warn(str(error), RuntimeWarning, stacklevel=2)

        raised = None

        for listener in waiting:
            try:
                listener(error)
            except Exception as e:  # every one of them hears it
                raised = raised or e

        if raised is not None:
            raise raised

    def _handle_custom_msg(self, content, buffers):
        if content.get("msg_type") == "answer":
            self._receive_answer(content, buffers)
            return

        if content.get("msg_type") == "answer_error":
            self._receive_failure(content)
            return

        if content.get("msg_type") == "fetch_widget_module":
            self.send({"msg_type": "widget_module"}, buffers=[_MODULE.read_bytes()])
            return

        if content.get("msg_type") == "fetch_widget_asset":
            name = content.get("name")
            asset = _STATIC / name if name in _ASSETS else None
            payload = [asset.read_bytes()] if asset is not None and asset.is_file() else []

            self.send({"msg_type": "widget_asset", "name": name}, buffers=payload)
            return

        super()._handle_custom_msg(content, buffers)

    _kind = Unicode("").tag(sync=True)
    _synced_props = List(Unicode()).tag(sync=True)

    @default("_synced_props")
    def _default_synced_props(self):
        return sorted(
            name
            for name, trait in self.traits().items()
            if "sync" in trait.metadata
            and not name.startswith("_")
            and name not in _BASE_TRAITS
        )


class K3DModelWidget(K3DAnyWidget):
    """Model-only widgets (scene objects, voxel chunks): stub front end, no view."""

    _esm = _MODEL_STUB
