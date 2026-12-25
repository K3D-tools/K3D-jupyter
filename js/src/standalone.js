const fflate = require('fflate');
const msgpack = require('./core/lib/helpers/msgpackCodec');
const K3DTransferFunctionEditor = require('./core/lib/transferFunctionEditorCore');
const serialize = require('./core/lib/helpers/serialize');
const K3D = require('./core/Core');
const timeSeries = require('./core/lib/timeSeries');
const ThreeJsProvider = require('./providers/threejs/provider');
const _ = require('./lodash');
const bvhWorkerSource = require('./core/lib/bvhWorkerSource');
const oidnWeightsSource = require('./core/lib/oidnWeightsSource');
const { version } = require('./version');

const Float16Array = require('./core/lib/helpers/float16Array');

window.Float16Array = Float16Array;

require('katex/dist/katex.min.css');

// The chunk is a sibling of this bundle, but the page can live anywhere: try the copy next to
// the script tag that loaded the bundle, then the AMD loader's base, then the published copy
// of exactly this version. The source is run from a blob, so it need not share this origin -
// only be readable. Nothing readable means the BVH is built on the main thread; a development
// build is unpublished, so that is the answer it gets. Failure is remembered: unlike a kernel,
// a page that has no copy now will not grow one.
let bvhWorkerMissing = false;

// where a sibling file of this bundle can be: next to the script, the AMD base, or the release
function siblingUrls(name) {
    const amd = window.requirejs || window.require;
    const bundle = Array.prototype.filter.call(
        window.document.getElementsByTagName('script'),
        (tag) => /(standalone|k3d)\.js(\?|$)/.test(tag.src),
    )[0];
    const candidates = [];

    if (bundle) {
        candidates.push(new URL(name, bundle.src).href);
    }

    if (amd && amd.toUrl) {
        candidates.push(amd.toUrl(name));
    }

    // must match webpack's publicPath for this bundle
    candidates.push(`https://unpkg.com/k3d@${version}/dist/${name}`);

    return candidates;
}

bvhWorkerSource.provide(() => {
    if (bvhWorkerMissing) {
        return null;
    }

    const candidates = siblingUrls('k3d-bvh-worker.js');

    function readable(source, url) {
        if (source) {
            return Promise.resolve(source);
        }

        return fetch(url).then((response) => (response.ok ? response.text() : null), () => null);
    }

    const found = candidates.reduce(
        (chain, url) => chain.then((source) => readable(source, url)),
        Promise.resolve(null),
    );

    return found.then((source) => {
        bvhWorkerMissing = source === null;

        return source;
    });
});

oidnWeightsSource.provide((name) => siblingUrls(name).reduce(
    (chain, url) => chain.then((bytes) => bytes || fetch(url).then(
        (response) => (response.ok ? response.arrayBuffer() : null),
        () => null,
    )),
    Promise.resolve(null),
));

/**
 * Decode msgpack data using the custom codec.
 * @param {Uint8Array|ArrayBuffer} data - The data to decode.
 * @returns {Object} Decoded object.
 */
function msgpackDecode(data) {
    return msgpack.decode(data);
}

/**
 * Create a K3D instance and load a binary snapshot into the given DOM node.
 * Handles decompression, decoding, and error reporting.
 * @param {ArrayBuffer} data - The binary snapshot data.
 * @param {HTMLElement} targetDOMNode - The DOM node to attach the K3D instance to.
 * @returns {Promise<Object>} Resolves to the K3D instance.
 */
function CreateK3DAndLoadBinarySnapshot(data, targetDOMNode) {
    return new Promise((resolve, reject) => {
        let K3DInstance;
        // Decompress the data using fflate
        fflate.unzlib(new Uint8Array(data), (err, decompressData) => {
            if (!err) {
                data = decompressData;
            }

            try {
                data = msgpackDecode(data);
            } catch (e) {
                console.error('K3D: failed to decode snapshot data', e);
                return reject(e);
            }

            try {
                // Create the K3D instance with the decoded plot. standaloneGUI
                // restricts the environment dropdown to what a kernel-less page
                // can regenerate (procedural presets, sideloads, the baked map)
                K3DInstance = new K3D(
                    ThreeJsProvider,
                    targetDOMNode,
                    ({ ...data.plot, standaloneGUI: true }),
                );
            } catch (e) {
                console.error(e);
                return reject(e);
            }
            // Set the snapshot and camera, then resolve
            return K3DInstance.setSnapshot(data).then(() => {
                setTimeout(() => {
                    if (data.plot.camera.length > 0) {
                        K3DInstance.setCamera(data.plot.camera);
                        K3DInstance.applyCameraAnimation();
                    }

                    // unconditionally: a snapshot without a camera still has to be drawn, and in
                    // cinematic this is the only thing that starts the accumulation - the raster
                    // modes hide the omission behind their own refresh loop
                    K3DInstance.render();
                }, 10);
                return resolve(K3DInstance);
            }).catch((e) => {
                console.error('K3D: failed to apply snapshot', e);
                return reject(e);
            });
        });
    });
}

/**
 * Exported API for standalone K3D usage.
 * @type {Object}
 */
module.exports = {
    K3D,
    // Deliberately narrow: public API, not the whole module.
    timeSeries: {
        interpolateTimeSeries: timeSeries.interpolateTimeSeries,
        getObjectsWithTimeSeriesAndMinMax: timeSeries.getObjectsWithTimeSeriesAndMinMax,
        getTimeSeriesTimes: timeSeries.getTimeSeriesTimes,
    },
    msgpackDecode,
    serialize,
    CreateK3DAndLoadBinarySnapshot,
    TransferFunctionEditor: K3DTransferFunctionEditor,
    ThreeJsProvider,
    _,
    version: require('./version').version,
};
