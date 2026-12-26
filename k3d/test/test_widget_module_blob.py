"""widget.mjs must load from a blob: URL, the only way the widget layer ever loads it.

The loader in k3d/_widget.py gets the module's bytes over the comm and imports them from
URL.createObjectURL. Inside the module import.meta.url is then that blob: URL, and no relative URL
resolves against it: one `new URL("./", import.meta.url)` run on load throws, and no plot draws in
Jupyter, VS Code or shinywidgets while the snapshots and the docs (standalone.js) look fine. 3.3.0
shipped exactly that, from a dependency's worker fallback (#587).
"""

import base64

import pytest

# webpack's baseURI runtime global: emitted, and set from import.meta.url on load, as soon as any
# bundled module turns `new URL(..., import.meta.url)` into an asset URL
BASE_URI_RUNTIME = "__webpack_require__.b"

IMPORT_FROM_BLOB = """
const done = arguments[arguments.length - 1];
const bytes = Uint8Array.from(atob(arguments[0]), (c) => c.charCodeAt(0));
const url = URL.createObjectURL(new Blob([bytes], { type: 'text/javascript' }));

import(url).then(
    (module) => done({ loaded: true, hooks: Object.keys(module.default || {}).sort() }),
    (error) => done({ loaded: false, error: String(error) }),
).finally(() => URL.revokeObjectURL(url));
"""


def _module_source():
    from k3d._widget import _MODULE

    return _MODULE.read_text(encoding="utf-8")


def test_widget_module_reads_no_base_url_on_load(bundle):
    # The fast guard, for the CI job without a browser: the runtime that resolves chunks and assets
    # against the module's own URL must not be in the module at all.
    assert BASE_URI_RUNTIME not in _module_source(), (
        "widget.mjs resolves URLs against import.meta.url on load, which throws when the module "
        "is imported from a blob: URL - find the `new URL(..., import.meta.url)` webpack turned "
        "into an asset and switch its url parsing off (js/webpack.config.js)"
    )


def test_widget_module_imports_from_a_blob_url():
    # The real thing: the module imported the way the loader imports it, in the browser.
    from k3d._widget import _MODULE

    source = base64.b64encode(_MODULE.read_bytes()).decode("ascii")
    result = pytest.headless.browser.execute_async_script(IMPORT_FROM_BLOB, source)

    assert result["loaded"], result.get("error")
    # anywidget's two hooks: what the loader hands on
    assert {"initialize", "render"} <= set(result["hooks"])


LOADER_WITH_DEAD_MODELS = """
const [loader, dead, live] = arguments;
const done = arguments[arguments.length - 1];
const kept = globalThis.__k3dWidgetModule;
const MODULE = "export default { initialize() {}, render({ el }) { el.textContent = 'drawn'; } };";
const importText = (text) => import(URL.createObjectURL(new Blob([text], { type: 'text/javascript' })));
const asked = [];

function model(name, answers) {
    const listeners = [];

    return {
        on: (event, f) => listeners.push(f),
        off: () => {},
        send: (msg) => {
            asked.push(name);
            if (answers) {
                setTimeout(() => listeners.forEach((f) => f(
                    { msg_type: 'widget_module' }, [new TextEncoder().encode(MODULE)],
                )), 20);
            }
        },
    };
}

delete globalThis.__k3dWidgetModule;
importText(loader).then(async ({ default: hooks }) => {
    const els = [];
    const show = (name, answers) => {
        const el = document.createElement('div');
        els.push(el);
        hooks.render({ model: model(name, answers), el });
    };

    for (let i = 0; i < dead; i++) { show('dead', false); }
    await new Promise((r) => { setTimeout(r, 100); });
    for (let i = 0; i < live; i++) { show('live', true); }
    await new Promise((r) => { setTimeout(r, 2500); });
    globalThis.__k3dWidgetModule = kept;
    done({ asked, drawn: els.filter((el) => el.textContent === 'drawn').length });
}, (e) => done({ error: String(e) }));
"""


@pytest.mark.parametrize("dead, live", [(0, 3), (1, 1), (5, 2)])
def test_a_plot_of_a_saved_notebook_does_not_hold_up_the_live_ones(dead, live):
    # a model restored from saved widget state has no kernel, so its request is never answered
    from k3d._widget import _LOADER

    result = pytest.headless.browser.execute_async_script(LOADER_WITH_DEAD_MODELS, _LOADER, dead, live)

    assert result.get("drawn") == dead + live, result
    # megabytes each: the kernel is asked for the module once
    assert result["asked"].count("live") == 1
