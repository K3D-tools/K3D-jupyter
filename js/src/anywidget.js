// anywidget front-end module (AFM) for K3D. One ESM serves all widget classes;
// the python side stamps _kind on every class and the hooks dispatch on it.
import 'katex/dist/katex.min.css';
import * as fflate from 'fflate';
import _ from './lodash';
import K3D from './core/Core';
import K3DTransferFunctionEditor from './core/lib/transferFunctionEditorCore';
import serialize from './core/lib/helpers/serialize';
import buffer from './core/lib/helpers/buffer';
import msgpack from './core/lib/helpers/msgpackCodec';
import ThreeJsProvider from './providers/threejs/provider';
import { viewModes } from './core/lib/viewMode';
import bvhWorkerSource from './core/lib/bvhWorkerSource';
import oidnWeightsSource from './core/lib/oidnWeightsSource';

// the module can be instantiated more than once (one _esm per widget class), and the
// object/chunk stub modules may have created the registry first, so every field is
// ensured rather than assigned
globalThis.__k3dWidgets = globalThis.__k3dWidgets || {};
const REG = globalThis.__k3dWidgets;

REG.objects = REG.objects || {};
REG.chunks = REG.chunks || {};
REG.plots = REG.plots || [];
REG.pending = REG.pending || [];

function runOnEveryPlot(id, cb) {
    REG.plots.forEach((plot) => {
        if (plot.model.get('object_ids').indexOf(id) !== -1) {
            cb(plot, plot.K3DInstance.getObjectById(id));
        }
    });
}

// the views of one plot on this page, oldest first
function viewsOf(model) {
    return REG.plots.filter((v) => v.K3DInstance && v.model.get('_plot_id') === model.get('_plot_id'));
}

function deserialized(model, key) {
    return serialize.deserialize(model.get(key));
}

// This module is imported from a blob URL, so nothing next to it has a resolvable URL: its
// worker chunk and the denoiser weights come from the kernel that served the module. A kernel
// answers when it is free, which may be after the rest of the cell, so a request has no
// deadline of its own: it stays open, and what comes is kept for whoever asks next.
REG.assets = REG.assets || {};

// through every view that has not asked yet: the kernel behind an older one may be gone
function askForAsset(name) {
    const entry = REG.assets[name];

    REG.plots.filter((view) => !entry.asked.has(view)).forEach((view) => {
        entry.asked.add(view);

        // the comm can be gone, as in saveChanges
        try {
            view.model.send({ msg_type: 'fetch_widget_asset', name });
            // an unknown name is answered empty, and after the file: if this comes back alone,
            // the kernel has answered and the file was lost on the way
            view.model.send({ msg_type: 'fetch_widget_asset', name: `${name}#after` });
        } catch (e) {
            console.warn(e);
        }
    });
}

function receiveAsset(msg, buffers) {
    const lost = String(msg.name).endsWith('#after');
    const name = lost ? msg.name.slice(0, -6) : msg.name;
    const entry = REG.assets[name];

    if (!entry || entry.settled) {
        return;
    }

    if (lost || !buffers || buffers.length === 0) {
        // not kept: the next one to need the file asks again
        delete REG.assets[name];
        entry.settle(null);

        return;
    }

    const raw = buffers[0];

    entry.settled = true;
    entry.settle((raw instanceof Uint8Array ? raw : new Uint8Array(raw.buffer || raw)).slice());
}

/**
 * Resolves with the file, or null when the kernel does not have it.
 * @param {Number|null} patience ms this caller can wait, counted from the first request; null
 * waits for the answer. The request stays open past it: a later call gets what came meanwhile.
 */
function fetchWidgetAsset(name, binary = false, patience = null) {
    if (!REG.assets[name]) {
        const entry = { asked: new WeakSet(), since: Date.now(), settled: false };

        entry.answer = new Promise((resolve) => { entry.settle = resolve; });
        REG.assets[name] = entry;
    }

    const { answer, since } = REG.assets[name];
    const decoded = answer.then((bytes) => {
        if (bytes === null) {
            return null;
        }

        return binary ? bytes.slice().buffer : new TextDecoder().decode(bytes);
    });

    askForAsset(name);

    if (patience === null) {
        return decoded;
    }

    return new Promise((resolve) => {
        const timer = setTimeout(() => resolve(null), Math.max(since + patience - Date.now(), 0));

        decoded.then((value) => {
            clearTimeout(timer);
            resolve(value);
        });
    });
}

// a BVH is the same wherever it is built: ten seconds of a busy kernel, then the main thread,
// and the worker from the build after its source came
bvhWorkerSource.provide(() => fetchWidgetAsset('k3d-bvh-worker.mjs', false, 10000));
// a denoised image is another image: who can wait and for how long is the renderer's to say
oidnWeightsSource.provide((name) => fetchWidgetAsset(name, true), { late: true });

/* ------------------------------------------------------------------------- */
/* object relay                                                               */
/*                                                                            */
/* Colab (and any frontend that materialises widget models lazily) renders    */
/* each output in its own context: the plot model exists there, but the       */
/* object models never do - object_ids are plain integers, not model          */
/* references. The plot's own comm relays their state instead, in the .k3d    */
/* binary snapshot encoding (zlib over msgpack).                              */
/* ------------------------------------------------------------------------- */

function relayU8(buffers) {
    const b = buffers[0];

    return new Uint8Array(b.buffer, b.byteOffset || 0, b.byteLength);
}

function registerRelayedObject(dict) {
    const attrs = {};

    Object.keys(dict).forEach((k) => {
        attrs[k] = serialize.deserialize(dict[k]);
    });

    const existing = REG.objects[attrs.id];

    // a live model is authoritative - the relay only fills contexts without one
    if (existing && existing.model) {
        return existing.attributes;
    }

    REG.objects[attrs.id] = { model: null, attributes: attrs };

    return attrs;
}

function registerRelayedChunk(dict) {
    const attrs = {};

    Object.keys(dict).forEach((k) => {
        attrs[k] = serialize.deserialize(dict[k]);
    });

    REG.chunks[attrs.id] = { attributes: attrs };
}

// completion only: a load() resolves to the object's json and its Object3D, and this list is
// cleared solely by an explicit 'render', which render_on_change never sends
function trackRender(view, work) {
    view.renderPromises.push(Promise.resolve(work).then(() => undefined));
}

function requestMissingObjects(view, ids) {
    const missing = ids.filter((id) => !REG.objects[id] && !view.pendingFetch.has(id));

    if (missing.length === 0) {
        return;
    }

    missing.forEach((id) => view.pendingFetch.add(id));
    view.model.send({ msg_type: 'fetch_objects', ids: missing });
}

// typed arrays ride to the kernel as plain msgpack bin + dtype, so the python
// side can read them with from_json instead of a custom ext codec
function relayEncodableValue(value) {
    if (!value) {
        return value;
    }

    const encoded = { ...value };
    let touched = false;

    // compressed_data as well as data: from_json reads whichever the payload carries, and an
    // object with compression_level > 0 sends only the compressed one
    ['data', 'compressed_data'].forEach((key) => {
        const view = value[key];

        if (view && view.buffer) {
            encoded[key] = new Uint8Array(view.buffer, view.byteOffset, view.byteLength);
            touched = true;
        }
    });

    return touched ? encoded : value;
}

// deserialized snapshot of every synced trait - the equivalent of the old
// Backbone model.attributes that K3DInstance.load/reload consumes
function attrsOf(model) {
    const attrs = {};

    model.get('_synced_props').forEach((key) => {
        attrs[key] = deserialized(model, key);
    });

    return attrs;
}

function saveChanges(model, key, value, { owner = model, always = false } = {}) {
    // model.set fires 'change:' listeners synchronously - the bridges below must not
    // reload the scene for a change the scene itself just produced (a second reload
    // in the same tick double-creates the object and orphans one copy)
    owner._k3dOwnChange = (owner._k3dOwnChange || 0) + 1;

    // the comm can be gone (kernel restart, page teardown) - a failed echo must not throw
    try {
        if (always) {
            // painting voxels edits the very array the model holds, which then equals the new value
            model.set(key, null);
        }

        // a copy: the scene edits its arrays in place, and a model holding the same one sees no change
        model.set(key, _.cloneDeep(value));
        model.save_changes();
    } catch (e) {
        console.warn(e);
    } finally {
        owner._k3dOwnChange -= 1;
    }
}

// the kernel reads what is sent during a cell after it: each time and camera names the one set in
// Python it follows, so that an older one does not undo it, and the last correction seen here
function saveAnswered(view, key, value) {
    view._k3dOwnChange = (view._k3dOwnChange || 0) + 1;
    view.model.set(`_${key}_answer`, [
        view.model.get(`_${key}_rev`), _.cloneDeep(value), view.model.get(`_${key}_fix`),
    ]);
    view._k3dOwnChange -= 1;
    saveChanges(view.model, key, value, { owner: view });
}

// whether the controls made something else of a camera than its rounding
function isCorrected(camera, asked) {
    const reach = Math.max(...asked.map(Math.abs));

    return asked.length === 9 && camera.some((v, i) => Math.abs(v - asked[i]) > (i < 6 ? reach : 1) * 1e-6);
}

// a notebook server drops a message over 10 MB, and the widget then waits for its receipt for good
const PART = 2000000;

/**
 * Answers the kernel in messages of a size that gets through; k3d/_widget.py puts them together.
 * @param {String|Uint8Array} value bytes are the msgpack of the trait's wire form
 * @param {Number} request the question answered: another page may answer it too
 */
function sendAnswer(model, key, value, request = null) {
    const parts = [];

    for (let start = 0, end; start === 0 || start < value.length; start = end) {
        end = Math.min(start + PART, value.length) || 1;

        // both halves of a surrogate pair travel together
        if (end < value.length && typeof (value) === 'string' && (value.charCodeAt(end - 1) & 0xFC00) === 0xD800) {
            end += 1;
        }

        parts.push(value.slice(start, end));
    }

    const answer = {
        msg_type: 'answer', key, request, sender: Math.random(), count: parts.length,
    };

    // the comm can be gone, as in saveChanges
    try {
        parts.forEach((part) => {
            if (typeof (part) === 'string') {
                model.send({ ...answer, part });
            } else {
                model.send(answer, undefined, [part]);
            }
        });
    } catch (e) {
        console.warn(e);
    }
}

// A question the page cannot answer is answered all the same, or the kernel waits for good.
// A message of its own: a kernel that does not know it lets it pass.
function sendFailure(model, { msg_type: type, request = null }, reason) {
    const error = String((reason && reason.message) || reason);

    console.error(`K3D: ${type} failed.`, reason);

    // the comm can be gone, as in saveChanges
    try {
        model.send({
            msg_type: 'answer_error', key: type.replace('fetch_', ''), request, error,
        });
    } catch (e) {
        console.warn(e);
    }
}

// a changed trait goes to the json every view shares, then to each view that does not show it yet
function applyObjectChange(id, key, value, origin = null) {
    REG.objects[id].attributes[key] = value;

    REG.plots.forEach((plot) => {
        if (plot !== origin) {
            plot.refreshObject(id, { [key]: value });
        }
    });
}

// K3D needs a laid-out node; anywidget can call render before el joins the document
function whenConnected(el) {
    return new Promise((resolve) => {
        (function check() {
            if (el.isConnected) {
                resolve();
            } else {
                requestAnimationFrame(check);
            }
        }());
    });
}

/* ------------------------------------------------------------------------- */
/* objects                                                                    */
/* ------------------------------------------------------------------------- */

function initObject({ model }) {
    const attrs = attrsOf(model);

    REG.objects[attrs.id] = { model, attributes: attrs };

    model.get('_synced_props').forEach((key) => {
        model.on(`change:${key}`, () => {
            if (model._k3dOwnChange) {
                return;
            }

            applyObjectChange(attrs.id, key, deserialized(model, key));
        });
    });

    model.on('msg:custom', (msg) => {
        if (msg.msg_type === 'fetch') {
            let property = attrs[msg.field];

            if (property && typeof (property.data) !== 'undefined'
                && typeof (property.shape) !== 'undefined') {
                property = serialize.serialize({
                    data: property.data,
                    shape: property.shape,
                    compression_level: attrs.compression_level,
                });
            } else if (Array.isArray(property)) {
                property = serialize.serialize(property);
            } else if (property && property.timeSeries) {
                property = serialize.serialize(_.pickBy(property, (v, k) => k !== 'timeSeries'));
            } else if (_.isObject(property) && property !== null) {
                // force change detection for plain objects echoed back unchanged
                property = { ...property, _lastModified: Date.now() };
            }

            const { data, compressed_data: compressed } = property || {};

            if (((compressed || data || {}).byteLength || 0) > PART) {
                sendAnswer(model, msg.field, msgpack.encode(relayEncodableValue(property)));
            } else {
                saveChanges(model, msg.field, property, { always: true });
            }
        }

        if (msg.msg_type === 'shadow_map_update' && attrs.type === 'Volume') {
            runOnEveryPlot(attrs.id, (plot, objInstance) => {
                if (objInstance && objInstance.refreshLightMap) {
                    objInstance.refreshLightMap(msg.direction);
                    plot.K3DInstance.render();
                }
            });
        }
    });

    return () => {
        delete REG.objects[attrs.id];
    };
}

/* ------------------------------------------------------------------------- */
/* voxel chunks                                                               */
/* ------------------------------------------------------------------------- */

function initChunk({ model }) {
    const attrs = attrsOf(model);

    REG.chunks[attrs.id] = { attributes: attrs };

    model.get('_synced_props').forEach((key) => {
        model.on(`change:${key}`, () => {
            if (model._k3dOwnChange) {
                return;
            }

            attrs[key] = deserialized(model, key);

            // a hidden group has no instance to update: REG.chunks is what rebuilds it
            REG.plots.filter((plot) => plot.K3DInstance).forEach((plot) => plot.K3DInstance.updateChunk(attrs));
        });
    });

    return () => {
        delete REG.chunks[attrs.id];
    };
}

/* ------------------------------------------------------------------------- */
/* plot                                                                       */
/* ------------------------------------------------------------------------- */

function deserializedEnvironment(model) {
    const env = model.get('environment');

    if (env !== null && typeof (env) === 'object') {
        const result = serialize.deserialize(env);

        // the catalog name rides along for the GUI
        if (env.name) {
            result.name = env.name;
        }

        return result;
    }

    return env;
}

// every handler is a 1:1 bridge trait -> K3DInstance setter, same as the old PlotView
const PLOT_HANDLERS = {
    camera_auto_fit: (v) => v.K3DInstance.setCameraAutoFit(v.model.get('camera_auto_fit')),
    lighting: (v) => v.K3DInstance.setDirectionalLightingIntensity(v.model.get('lighting')),
    time: (v) => {
        const { requestedTime, parameters } = v.K3DInstance;

        // the time asked for, not the one shown: it is what a series added later starts at
        if ((requestedTime === undefined ? parameters.time : requestedTime) !== v.model.get('time')) {
            trackRender(v, v.K3DInstance.setTime(v.model.get('time')));
        }
    },
    custom_data: (v) => {
        v.K3DInstance.parameters.customData = v.model.get('custom_data');
    },
    fps: (v) => v.K3DInstance.setFps(v.model.get('fps')),
    time_speed: (v) => v.K3DInstance.setTimeSpeed(v.model.get('time_speed')),
    time_interpolation: (v) => v.K3DInstance.setTimeInterpolation(v.model.get('time_interpolation')),
    grid_auto_fit: (v) => v.K3DInstance.setGridAutoFit(v.model.get('grid_auto_fit')),
    grid_visible: (v) => v.K3DInstance.setGridVisible(v.model.get('grid_visible')),
    grid_color: (v) => v.K3DInstance.setGridColor(v.model.get('grid_color')),
    label_color: (v) => v.K3DInstance.setLabelColor(v.model.get('label_color')),
    depth_peels: (v) => v.K3DInstance.setDepthPeels(v.model.get('depth_peels')),
    renderer: (v) => v.K3DInstance.setRenderer(v.model.get('renderer')),
    environment: (v) => v.K3DInstance.setEnvironment(deserializedEnvironment(v.model)),
    environment_rotation: (v) => v.K3DInstance.setEnvironmentRotation(v.model.get('environment_rotation')),
    tone_mapping: (v) => v.K3DInstance.setToneMapping(v.model.get('tone_mapping')),
    ao_radius: (v) => v.K3DInstance.setAORadius(v.model.get('ao_radius')),
    ao_strength: (v) => v.K3DInstance.setAOStrength(v.model.get('ao_strength')),
    cinematic_samples: (v) => v.K3DInstance.setCinematicSamples(v.model.get('cinematic_samples')),
    cinematic_bounces: (v) => v.K3DInstance.setCinematicBounces(v.model.get('cinematic_bounces')),
    cinematic_glossy_filter: (v) => v.K3DInstance.setCinematicGlossyFilter(v.model.get('cinematic_glossy_filter')),
    cinematic_seed: (v) => v.K3DInstance.setCinematicSeed(v.model.get('cinematic_seed')),
    cinematic_denoise: (v) => v.K3DInstance.setCinematicDenoise(v.model.get('cinematic_denoise')),
    cinematic_bokeh_size: (v) => v.K3DInstance.setCinematicBokehSize(v.model.get('cinematic_bokeh_size')),
    cinematic_focus_distance: (v) => v.K3DInstance.setCinematicFocusDistance(v.model.get('cinematic_focus_distance')),
    cinematic_aperture_blades: (v) => v.K3DInstance
        .setCinematicApertureBlades(v.model.get('cinematic_aperture_blades')),
    fps_meter: (v) => v.K3DInstance.setFpsMeter(v.model.get('fps_meter')),
    screenshot_scale: (v) => v.K3DInstance.setScreenshotScale(v.model.get('screenshot_scale')),
    voxel_paint_color: (v) => v.K3DInstance.setVoxelPaint(v.model.get('voxel_paint_color')),
    background_color: (v) => v.K3DInstance.setClearColor(v.model.get('background_color')),
    height: (v) => { v.containerEnvelope.style.height = `${v.model.get('height')}px`; },
    grid: (v) => v.K3DInstance.setGrid(v.model.get('grid')),
    render_on_change: (v) => v.K3DInstance.setRenderOnChange(v.model.get('render_on_change')),
    camera: (v) => {
        const asked = Array.from(v.model.get('camera'));

        // the kernel knows the camera it sent
        v.pendingCamera = null;
        v.cameraFromKernel = true;

        try {
            v.K3DInstance.setCamera(asked);
        } finally {
            v.cameraFromKernel = false;
        }

        const camera = v.K3DInstance.getWorld().controls.getCameraArray();

        if (isCorrected(camera, asked)) {
            saveAnswered(v, 'camera', camera);
        }
    },
    camera_animation: (v) => v.K3DInstance.setCameraAnimation(v.model.get('camera_animation')),
    clipping_planes: (v) => v.K3DInstance.setClippingPlanes(v.model.get('clipping_planes')),
    slice_viewer_mask_object_ids: (v) => v.K3DInstance.setSliceViewerMaskObjects(
        v.model.get('slice_viewer_mask_object_ids'),
    ),
    object_ids: (v) => {
        const previous = v.objectIds;
        const current = v.model.get('object_ids');

        v.objectIds = current;

        _.difference(previous, current).forEach((id) => {
            trackRender(v, v.K3DInstance.removeObject(id));
        });

        const added = _.difference(current, previous);

        added.forEach((id) => {
            if (REG.objects[id]) {
                trackRender(v, v.K3DInstance.load({ objects: [REG.objects[id].attributes] }));
            }
        });

        // models absent in this context (Colab renders outputs in isolated frames)
        // arrive over the plot comm as an objects_state message
        requestMissingObjects(v, added);
    },
    menu_visibility: (v) => v.K3DInstance.setMenuVisibility(v.model.get('menu_visibility')),
    colorbar_object_id: (v) => v.K3DInstance.setColorMapLegend(v.model.get('colorbar_object_id')),
    slice_viewer_object_id: (v) => v.K3DInstance.setSliceViewer(v.model.get('slice_viewer_object_id')),
    slice_viewer_direction: (v) => v.K3DInstance.setSliceViewerDirection(v.model.get('slice_viewer_direction')),
    colorbar_scientific: (v) => v.K3DInstance.setColorbarScientific(v.model.get('colorbar_scientific')),
    rendering_steps: (v) => v.K3DInstance.setRenderingSteps(v.model.get('rendering_steps')),
    axes: (v) => v.K3DInstance.setAxes(v.model.get('axes')),
    camera_no_rotate: (v) => PLOT_HANDLERS._cameraLock(v),
    camera_no_zoom: (v) => PLOT_HANDLERS._cameraLock(v),
    camera_no_pan: (v) => PLOT_HANDLERS._cameraLock(v),
    _cameraLock: (v) => v.K3DInstance.setCameraLock(
        v.model.get('camera_no_rotate'),
        v.model.get('camera_no_zoom'),
        v.model.get('camera_no_pan'),
    ),
    camera_rotate_speed: (v) => PLOT_HANDLERS._cameraSpeeds(v),
    camera_zoom_speed: (v) => PLOT_HANDLERS._cameraSpeeds(v),
    camera_pan_speed: (v) => PLOT_HANDLERS._cameraSpeeds(v),
    _cameraSpeeds: (v) => v.K3DInstance.setCameraSpeeds(
        v.model.get('camera_rotate_speed'),
        v.model.get('camera_zoom_speed'),
        v.model.get('camera_pan_speed'),
    ),
    camera_fov: (v) => v.K3DInstance.setCameraFOV(v.model.get('camera_fov')),
    camera_damping_factor: (v) => v.K3DInstance.setCameraDampingFactor(v.model.get('camera_damping_factor')),
    camera_up_axis: (v) => v.K3DInstance.setCameraUpAxis(v.model.get('camera_up_axis')),
    axes_helper: (v) => v.K3DInstance.setAxesHelper(v.model.get('axes_helper')),
    axes_helper_colors: (v) => v.K3DInstance.setAxesHelperColors(v.model.get('axes_helper_colors')),
    snapshot_type: (v) => v.K3DInstance.setSnapshotType(v.model.get('snapshot_type')),
    name: (v) => v.K3DInstance.setName(v.model.get('name')),
    mode: (v) => v.K3DInstance.setViewMode(v.model.get('mode')),
    minimum_fps: (v) => v.K3DInstance.setMinimumFps(v.model.get('minimum_fps')),
    camera_mode: (v) => v.K3DInstance.setCameraMode(v.model.get('camera_mode')),
    manipulate_mode: (v) => v.K3DInstance.setManipulateMode(v.model.get('manipulate_mode')),
    hidden_object_ids: (v) => v.K3DInstance.setHiddenObjectIds(v.model.get('hidden_object_ids')),
    additional_js_code: (v) => {
        v.K3DInstance.setAdditionalJsCode(v.model.get('additional_js_code'));
        v.evalInContext();
    },
};

const ANSWERS = {
    fetch_screenshot(view, {
        mime = 'image/png', quality, only_canvas: onlyCanvas, request,
    }) {
        const { K3DInstance } = view;

        const scale = K3DInstance.parameters.screenshotScale;

        // the kernel reads this answer after it has served the files the image needs: wait for them
        K3DInstance.kernelWaits = (K3DInstance.kernelWaits || 0) + 1;

        return K3DInstance.getScreenshot(scale, onlyCanvas, mime === 'image/jpeg').finally(() => {
            K3DInstance.kernelWaits -= 1;
        }).then((canvas) => {
            const url = canvas.toDataURL(mime, quality === null ? undefined : quality);

            // a browser that cannot encode the format quietly hands back a PNG
            if (!url.startsWith(`data:${mime}`)) {
                console.warn(`K3D: this browser cannot encode ${mime} screenshots, sending PNG.`);
            }

            sendAnswer(view.model, 'screenshot', url.split(',')[1], request);
        });
    },
    fetch_snapshot(view, obj) {
        sendAnswer(view.model, 'snapshot', view.K3DInstance.getHTMLSnapshot(obj.compression_level), obj.request);
    },
    fetch_gltf(view, { request }) {
        return view.K3DInstance.getGLTF().then((glb) => {
            sendAnswer(view.model, 'gltf', buffer.arrayBufferToBase64(glb), request);
        });
    },
};

function renderPlot({ model, el }) {
    const containerEnvelope = window.document.createElement('div');
    const container = window.document.createElement('div');

    containerEnvelope.style.cssText = [
        `height:${model.get('height')}px`,
        'position: relative',
    ].join(';');

    container.style.cssText = [
        'width: 100%',
        'height: 100%',
        'position: relative',
    ].join(';');

    containerEnvelope.appendChild(container);
    el.classList.add('k3d-plot');
    el.appendChild(containerEnvelope);

    const view = {
        model,
        containerEnvelope,
        K3DInstance: null,
        renderPromises: [],
        objectIds: model.get('object_ids'),
        pendingFetch: new Set(),
        lastCameraSync: Date.now(),
        cameraSyncTimeout: null,
        pendingCamera: null,
        cameraFromKernel: false,
        autoPlayed: false,
        evalInContext() {
            const K3DInstance = view.K3DInstance;
            // eslint-disable-next-line no-eval
            eval(K3DInstance.parameters.additionalJsCode);
        },
        refreshObject(id, changed) {
            if (model.get('object_ids').indexOf(id) !== -1) {
                trackRender(view, view.K3DInstance.reload(REG.objects[id].attributes, changed));
            }
        },
    };

    let disposed = false;
    // the model outlives the view: every listener left here answers for a dead plot
    const modelListeners = [];
    const listen = (event, handler) => {
        modelListeners.push([event, handler]);
        model.on(event, handler);
    };
    const resizeObserver = new ResizeObserver(() => {
        if (view.K3DInstance) {
            view.K3DInstance.resizeHelper();
        }
    });
    const contextMenuListener = (event) => {
        if (container.contains(event.target)) {
            event.preventDefault();
            event.stopPropagation();
        }
    };

    whenConnected(el).then(() => {
        if (disposed) {
            return;
        }

        REG.plots.push(view);

        listen('msg:custom', (obj, buffers) => {
            if (obj.msg_type === 'widget_asset') {
                receiveAsset(obj, buffers);
            }

            if (obj.msg_type === 'snapshot_source' && buffers && buffers.length > 0) {
                window.k3dCompressed = buffer.arrayBufferToBase64(buffers[0].buffer);
            }

            if (obj.msg_type === 'objects_state' && buffers && buffers.length > 0) {
                const state = msgpack.decode(fflate.unzlibSync(relayU8(buffers)));

                (state.chunkList || []).forEach(registerRelayedChunk);

                (state.objects || []).forEach((dict) => {
                    const attrs = registerRelayedObject(dict);

                    view.pendingFetch.delete(attrs.id);

                    if (model.get('object_ids').indexOf(attrs.id) !== -1
                        && !view.K3DInstance.getObjectById(attrs.id)) {
                        trackRender(view, view.K3DInstance.load({ objects: [attrs] }));
                    }
                });
            }

            if (obj.msg_type === 'object_patch' && buffers && buffers.length > 0) {
                const patch = msgpack.decode(fflate.unzlibSync(relayU8(buffers)));
                const entry = REG.objects[patch.id];

                // with a live model in this context the trait sync delivers the same
                // change - applying the relay copy too would reload twice
                if (entry && entry.model === null) {
                    applyObjectChange(patch.id, patch.key, serialize.deserialize(patch.value));
                }
            }

            // one answer to one question, however many views show the plot
            if (ANSWERS[obj.msg_type] && viewsOf(model)[0] === view) {
                // what was sent before the question is part of the answer
                Promise.allSettled(view.renderPromises).then(() => ANSWERS[obj.msg_type](view, obj))
                    .catch((reason) => {
                        const next = viewsOf(model)[0];

                        // this view was closed over the question: the next one has the same plot
                        if (disposed && next) {
                            return ANSWERS[obj.msg_type](next, obj);
                        }

                        throw reason;
                    })
                    .catch((reason) => sendFailure(model, obj, reason));
            }

            if (obj.msg_type === 'start_auto_play') {
                view.K3DInstance.startAutoPlay();
            }

            if (obj.msg_type === 'stop_auto_play') {
                const played = view.autoPlayed;

                view.K3DInstance.stopAutoPlay();

                // nothing to stop, but the time picked here was refused together with the ticks
                if (!played && viewsOf(model)[0] === view && !viewsOf(model).some((v) => v.autoPlayed)) {
                    saveAnswered(view, 'time', view.K3DInstance.parameters.time);
                }
            }

            if (obj.msg_type === 'reset_camera') {
                view.K3DInstance.resetCamera(obj.factor);
            }

            if (obj.msg_type === 'render') {
                if (view.renderPromises.length === 0) {
                    view.K3DInstance.refreshAfterObjectsChange(false, true);
                } else {
                    // allSettled: a failed load would otherwise hold every later render() back
                    Promise.allSettled(view.renderPromises).then((values) => {
                        view.K3DInstance.refreshAfterObjectsChange(false, true);

                        if (values.length === view.renderPromises.length) {
                            view.renderPromises = [];
                        }

                        const failed = values.find((value) => value.status === 'rejected');

                        if (failed) {
                            throw failed.reason;
                        }
                    });
                }
            }
        });

        Object.keys(PLOT_HANDLERS).forEach((key) => {
            if (key.charAt(0) === '_') {
                return;
            }
            listen(`change:${key}`, () => {
                if (view._k3dOwnChange) {
                    return;
                }

                PLOT_HANDLERS[key](view);
            });
        });

        try {
            view.K3DInstance = new K3D(ThreeJsProvider, container, {
                antialias: model.get('antialias'),
                logarithmicDepthBuffer: model.get('logarithmic_depth_buffer'),
                backend: model.get('backend'),
                lighting: model.get('lighting'),
                cameraMode: model.get('camera_mode'),
                viewMode: model.get('mode'),
                manipulateMode: model.get('manipulate_mode'),
                snapshotType: model.get('snapshot_type'),
                backendVersion: model.get('_backend_version'),
                screenshotScale: model.get('screenshot_scale'),
                menuVisibility: model.get('menu_visibility'),
                cameraAutoFit: model.get('camera_auto_fit'),
                cameraNoRotate: model.get('camera_no_rotate'),
                cameraNoZoom: model.get('camera_no_zoom'),
                cameraNoPan: model.get('camera_no_pan'),
                cameraRotateSpeed: model.get('camera_rotate_speed'),
                cameraZoomSpeed: model.get('camera_zoom_speed'),
                cameraPanSpeed: model.get('camera_pan_speed'),
                cameraDampingFactor: model.get('camera_damping_factor'),
                cameraFov: model.get('camera_fov'),
                colorbarObjectId: model.get('colorbar_object_id'),
                cameraAnimation: model.get('camera_animation'),
                sliceViewerMaskObjectIds: _.cloneDeep(model.get('slice_viewer_mask_object_ids')),
                sliceViewerObjectId: model.get('slice_viewer_object_id'),
                sliceViewerDirection: model.get('slice_viewer_direction'),
                name: model.get('name'),
                axes: model.get('axes'),
                axesHelper: model.get('axes_helper'),
                grid: model.get('grid'),
                fps: model.get('fps'),
                timeInterpolation: model.get('time_interpolation'),
                depthPeels: model.get('depth_peels'),
                renderer: model.get('renderer'),
                environment: deserializedEnvironment(model),
                environmentRotation: model.get('environment_rotation'),
                toneMapping: model.get('tone_mapping'),
                aoRadius: model.get('ao_radius'),
                aoStrength: model.get('ao_strength'),
                cinematicSamples: model.get('cinematic_samples'),
                cinematicBounces: model.get('cinematic_bounces'),
                cinematicGlossyFilter: model.get('cinematic_glossy_filter'),
                cinematicSeed: model.get('cinematic_seed'),
                cinematicDenoise: model.get('cinematic_denoise'),
                cinematicBokehSize: model.get('cinematic_bokeh_size'),
                cinematicFocusDistance: model.get('cinematic_focus_distance'),
                cinematicApertureBlades: model.get('cinematic_aperture_blades'),
                renderOnChange: model.get('render_on_change'),
                gridVisible: model.get('grid_visible'),
                gridColor: model.get('grid_color'),
                gridAutoFit: model.get('grid_auto_fit'),
                clippingPlanes: _.cloneDeep(model.get('clipping_planes')),
                labelColor: model.get('label_color'),
                voxelPaintColor: model.get('voxel_paint_color'),
                hiddenObjectIds: model.get('hidden_object_ids'),
                additionalJsCode: model.get('additional_js_code'),
                cameraUpAxis: model.get('camera_up_axis'),
                time: model.get('time'),
                timeSpeed: model.get('time_speed'),
                fpsMeter: model.get('fps_meter'),
                minimumFps: model.get('minimum_fps'),
                renderingSteps: model.get('rendering_steps'),
                axesHelperColors: model.get('axes_helper_colors'),
                colorbarScientific: model.get('colorbar_scientific'),
                customData: model.get('custom_data'),
                height: model.get('height'),
            });

            if (model.get('camera_auto_fit') === false) {
                view.K3DInstance.setCamera(model.get('camera'));
                view.K3DInstance.applyCameraAnimation();
            }
        } catch (e) {
            console.error(e);
            return;
        }

        // the cleanup below ends the plot, not a cell output folded for a while
        view.K3DInstance.keepDetached = true;
        view.K3DInstance.setClearColor(model.get('background_color'));
        view.K3DInstance.setChunkList(REG.chunks);

        model.get('object_ids').forEach((id) => {
            if (REG.objects[id]) {
                trackRender(view, view.K3DInstance.load({ objects: [REG.objects[id].attributes] }));
            }
        });

        requestMissingObjects(view, model.get('object_ids'));

        view.cameraChangeId = view.K3DInstance.on(view.K3DInstance.events.CAMERA_CHANGE, (control) => {
            if (view.cameraFromKernel) {
                return;
            }

            const now = Date.now();
            const sinceLast = now - view.lastCameraSync;

            if (sinceLast > 200) {
                view.lastCameraSync = now;
                view.pendingCamera = null;
                saveAnswered(view, 'camera', control);
                return;
            }

            view.pendingCamera = control;

            if (view.cameraSyncTimeout === null) {
                view.cameraSyncTimeout = setTimeout(() => {
                    view.cameraSyncTimeout = null;

                    if (view.pendingCamera) {
                        view.lastCameraSync = Date.now();
                        saveAnswered(view, 'camera', view.pendingCamera);
                        view.pendingCamera = null;
                    }
                }, 200 - sinceLast);
            }
        });

        view.GUIObjectChanges = view.K3DInstance.on(view.K3DInstance.events.OBJECT_CHANGE, (change) => {
            const entry = REG.objects[change.id];

            if (!entry) {
                return;
            }

            applyObjectChange(change.id, change.key, change.value, view);

            let { value } = change;

            if (value && value.data && value.shape) {
                value = serialize.serialize({
                    data: value.data,
                    shape: value.shape,
                    compression_level: entry.attributes.compression_level,
                });
            }

            // relayed objects have no model in this context - route the edit
            // through the plot comm instead
            if (entry.model === null) {
                view.model.send({ msg_type: 'object_change' }, undefined, [
                    fflate.zlibSync(msgpack.encode({
                        id: change.id,
                        key: change.key,
                        value: relayEncodableValue(value),
                    })),
                ]);
                return;
            }

            saveChanges(entry.model, change.key, value);
        });

        view.GUIParametersChanges = view.K3DInstance.on(
            view.K3DInstance.events.PARAMETERS_CHANGE,
            (change) => {
                if (change.key === 'time' && change.value !== model.get('time')) {
                    saveAnswered(view, 'time', change.value);
                } else {
                    saveChanges(model, change.key, change.value, { owner: view });
                }
            },
        );

        const playing = () => viewsOf(model).filter((v) => v.autoPlayed);

        view.K3DInstance.leadsTime = () => playing()[0] === view;

        view.autoPlayChange = view.K3DInstance.on(view.K3DInstance.events.AUTO_PLAY_CHANGE, (autoPlayed) => {
            const led = playing()[0] === view;

            view.autoPlayed = autoPlayed;
            saveChanges(model, '_auto_play', playing().length > 0, { owner: view });

            // the ticks before the stop may be refused: where the time came to rest is not one of them
            if (!autoPlayed && led) {
                saveAnswered(view, 'time', view.K3DInstance.parameters.time);
            }
        });

        // started before this view was there to hear it
        if (model.get('_auto_play')) {
            view.K3DInstance.startAutoPlay();
        }

        // a relayed object has no model in this context, so its callback travels over the
        // plot comm carrying the id the kernel needs to find the object
        const sendCallback = (id, message) => {
            const entry = REG.objects[id];

            if (!entry) {
                return;
            }

            if (entry.model) {
                entry.model.send(message);
            } else {
                view.model.send(_.extend({ K3DIdentifier: id }, message));
            }
        };

        view.voxelsCallback = view.K3DInstance.on(view.K3DInstance.events.VOXELS_CALLBACK, (param) => {
            sendCallback(param.object.K3DIdentifier, { msg_type: 'click_callback', coord: param.coord });
        });

        view.voxelsPainted = view.K3DInstance.on(view.K3DInstance.events.VOXELS_PAINTED, ({ id, coord, value }) => {
            runOnEveryPlot(id, (plot, objInstance) => {
                if (plot !== view && objInstance && objInstance.paint) {
                    objInstance.paint(coord, value);
                    plot.K3DInstance.render();
                }
            });
        });

        view.objectHoverCallback = view.K3DInstance.on(view.K3DInstance.events.OBJECT_HOVERED, (param) => {
            if (view.K3DInstance.parameters.viewMode === viewModes.callback) {
                sendCallback(param.K3DIdentifier, _.extend({ msg_type: 'hover_callback' }, param));
            }
        });

        view.objectClickCallback = view.K3DInstance.on(view.K3DInstance.events.OBJECT_CLICKED, (param) => {
            if (view.K3DInstance.parameters.viewMode === viewModes.callback) {
                sendCallback(param.K3DIdentifier, _.extend({ msg_type: 'click_callback' }, param));
            }
        });

        resizeObserver.observe(el);
        el.addEventListener('contextmenu', contextMenuListener, true);

        // a file an older view asked for and never got: this one's kernel may be another
        Object.keys(REG.assets).forEach(askForAsset);

        // the HTML-snapshot button embeds the standalone source - fetched from the
        // kernel once per page, since no script URL points at it any more
        if (!window.k3dCompressed) {
            model.send({ msg_type: 'fetch_snapshot_source' });
        }

        view.evalInContext();
    });

    return () => {
        disposed = true;
        _.pull(REG.plots, view);

        resizeObserver.disconnect();
        el.removeEventListener('contextmenu', contextMenuListener, true);

        if (view.K3DInstance) {
            view.K3DInstance.off(view.K3DInstance.events.CAMERA_CHANGE, view.cameraChangeId);
            view.K3DInstance.off(view.K3DInstance.events.OBJECT_CHANGE, view.GUIObjectChanges);
            view.K3DInstance.off(view.K3DInstance.events.PARAMETERS_CHANGE, view.GUIParametersChanges);
            view.K3DInstance.off(view.K3DInstance.events.AUTO_PLAY_CHANGE, view.autoPlayChange);
            view.K3DInstance.off(view.K3DInstance.events.VOXELS_CALLBACK, view.voxelsCallback);
            view.K3DInstance.off(view.K3DInstance.events.VOXELS_PAINTED, view.voxelsPainted);
            view.K3DInstance.off(view.K3DInstance.events.OBJECT_HOVERED, view.objectHoverCallback);
            view.K3DInstance.off(view.K3DInstance.events.OBJECT_CLICKED, view.objectClickCallback);
        }

        if (view.cameraSyncTimeout !== null) {
            clearTimeout(view.cameraSyncTimeout);
            view.cameraSyncTimeout = null;
        }

        modelListeners.forEach(([event, handler]) => model.off(event, handler));
        modelListeners.length = 0;

        if (view.K3DInstance) {
            view.K3DInstance.disable();
        }
    };
}

/* ------------------------------------------------------------------------- */
/* transfer function editor                                                   */
/* ------------------------------------------------------------------------- */

function renderTFEditor({ model, el }) {
    const containerEnvelope = window.document.createElement('div');
    const container = window.document.createElement('div');

    containerEnvelope.style.cssText = [
        `height:${model.get('height')}px`,
        'position: relative',
    ].join(';');

    container.style.cssText = [
        'width: 100%',
        'height: 100%',
        'position: relative',
    ].join(';');

    containerEnvelope.appendChild(container);
    el.appendChild(containerEnvelope);

    let instance = null;
    // change events fire synchronously on set - the flag mutes the echo of our own edits
    let ownEdit = false;

    let disposed = false;

    const resizeObserver = new ResizeObserver(() => {
        if (instance) {
            instance.refresh();
        }
    });

    function onColorMap() {
        if (!ownEdit && !instance.isDragging()) {
            instance.setColorMap(Array.from(deserialized(model, 'color_map').data));
        }
    }

    function onOpacityFunction() {
        if (!ownEdit && !instance.isDragging()) {
            instance.setOpacityFunction(Array.from(deserialized(model, 'opacity_function').data));
        }
    }

    whenConnected(el).then(() => {
        if (disposed) {
            return;
        }

        try {
            instance = new K3DTransferFunctionEditor(container, {
                height: model.get('height'),
                colorMap: Array.from(deserialized(model, 'color_map').data),
                opacityFunction: Array.from(deserialized(model, 'opacity_function').data),
            }, ((change) => {
                ownEdit = true;
                saveChanges(model, change.key, serialize.serialize({
                    data: new Float32Array(change.value),
                    shape: [change.value.length],
                }));
                ownEdit = false;
            }));
        } catch (e) {
            console.error(e);
            return;
        }

        model.on('change:color_map', onColorMap);
        model.on('change:opacity_function', onOpacityFunction);

        resizeObserver.observe(el);
    });

    return () => {
        disposed = true;
        resizeObserver.disconnect();
        model.off('change:color_map', onColorMap);
        model.off('change:opacity_function', onOpacityFunction);

        if (instance) {
            instance.dispose();
        }
    };
}

/* ------------------------------------------------------------------------- */
/* dispatch                                                                   */
/* ------------------------------------------------------------------------- */

// objects and chunks ship a ~1KB stub _esm - the full module would otherwise ride in
// the synced state of every instance. The stub queues models until this module loads
// and adopts them; anything created later is adopted directly through REG.adopt.
REG.adopt = (model) => (
    model.get('_kind') === 'chunk' ? initChunk({ model }) : initObject({ model })
);

REG.pending.splice(0).forEach((entry) => {
    if (!entry.cancelled && !entry.adopted) {
        entry.adopted = true;
        entry.cleanup = REG.adopt(entry.model);
    }
});

export default {
    initialize(ctx) {
        const kind = ctx.model.get('_kind');

        if (kind === 'object') {
            return initObject(ctx);
        }

        if (kind === 'chunk') {
            return initChunk(ctx);
        }

        return undefined;
    },

    render(ctx) {
        const kind = ctx.model.get('_kind');

        if (kind === 'plot') {
            return renderPlot(ctx);
        }

        if (kind === 'tf_editor') {
            return renderTFEditor(ctx);
        }

        // objects and chunks are model-only widgets - nothing to show
        return undefined;
    },
};
