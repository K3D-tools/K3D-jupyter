// Open Image Denoise over a converged accumulation, through oidn-webgpu.
//
// The network takes and returns CPU arrays, so the traced image crosses through the CPU:
// read back once, denoised in tiles, uploaded once.
// That is one round trip per converged frame, never per sample.
// the bundled build: lib/ is ESM with extensionless imports webpack refuses in a module package
const { initUNetFromBuffer } = require('oidn-webgpu/dist/oidn.js');
const oidnWeightsSource = require('../../../../core/lib/oidnWeightsSource');

// Fixed, not adaptive: the padding below has to know the tile the library will cut.
const TILE = 512;
const ALIGN = 16;
// the larger receptive field of the two OIDN topologies, should a model not report its own
const FALLBACK_RECEPTIVE_FIELD = 202;

const MODELS = {
    aux: 'rt_hdr_alb_nrm.tza',
    plain: 'rt_hdr.tza',
};

function alignUp(value) {
    return Math.ceil(value / ALIGN) * ALIGN;
}

// oidn-web 0.4.0 read past the end of an image smaller than its tile and returned NaN everywhere;
// oidn-webgpu 0.6.2 still extends aligned tiles past the right/bottom edge, so the padding stays
function paddedSize(width, height, receptiveField) {
    if (width <= TILE && height <= TILE) {
        const square = Math.max(alignUp(width), alignUp(height));

        return { width: square, height: square };
    }

    const overlap = alignUp(receptiveField / 2);
    const source = TILE + 2 * overlap;

    return { width: Math.max(width, source), height: Math.max(height, source) };
}

// index into a row of n, reflected at both ends without repeating the edge
function mirror(i, n) {
    if (n === 1) {
        return 0;
    }

    const period = 2 * n - 2;
    const k = i % period;

    return k < n ? k : period - k;
}

// mirrored copy of an RGBA image into a larger one: a repeated edge row draws streaks the denoiser keeps
function pad(data, width, height, toWidth, toHeight, Type) {
    if (toWidth === width && toHeight === height) {
        return data;
    }

    const out = new Type(toWidth * toHeight * 4);

    for (let y = 0; y < toHeight; y++) {
        const sy = mirror(y, height);

        out.set(data.subarray(sy * width * 4, (sy + 1) * width * 4), y * toWidth * 4);

        for (let x = width; x < toWidth; x++) {
            const from = (sy * width + mirror(x, width)) * 4;

            out.set(data.subarray(from, from + 4), (y * toWidth + x) * 4);
        }
    }

    return out;
}

function crop(data, fromWidth, width, height) {
    if (fromWidth === width) {
        return data.subarray(0, width * height * 4);
    }

    const out = new Float32Array(width * height * 4);

    for (let y = 0; y < height; y++) {
        out.set(data.subarray(y * fromWidth * 4, (y * fromWidth + width) * 4), y * width * 4);
    }

    return out;
}

module.exports = function createOIDN() {
    const unets = {};
    const loaded = {};
    const arrived = {};
    let abort = null;
    let unavailable = null;
    // one network, one pass at a time: the preview and a screenshot can both ask
    let queue = Promise.resolve();

    function unavailableReason() {
        if (unavailable !== null) {
            return unavailable;
        }

        if (typeof navigator === 'undefined' || !navigator.gpu) {
            unavailable = 'this browser has no WebGPU';
        }

        return unavailable;
    }

    // patience: ms to wait for the weights file, null for as long as it takes; building the
    // network from it is never cut short. The file is still taken after that, for the next image.
    function loadUNet(kind, patience = null) {
        if (patience !== null && !arrived[kind]) {
            return new Promise((resolve, reject) => {
                const timer = setTimeout(() => {
                    reject(new Error(`the denoiser weights ${MODELS[kind]} have not arrived yet`));
                }, patience);
                const network = loadUNet(kind);

                oidnWeightsSource.read(MODELS[kind]).then(() => {
                    clearTimeout(timer);
                    resolve(network);
                });
            });
        }

        if (!unets[kind]) {
            unets[kind] = oidnWeightsSource.read(MODELS[kind]).then((weights) => {
                arrived[kind] = weights !== null;

                if (weights === null) {
                    throw new Error(`the denoiser weights ${MODELS[kind]} could not be read`);
                }

                return initUNetFromBuffer(weights, undefined, {
                    hdr: true,
                    aux: kind === 'aux',
                    maxTileSize: TILE,
                    dynamicTile: false,
                });
            });
            unets[kind].then(() => {
                loaded[kind] = true;
            }, () => null);
            // a failed load is not cached: the next converged frame may find the file
            unets[kind].catch(() => {
                delete unets[kind];
            });
        }

        return unets[kind];
    }

    // resolves with the denoised floats, or null when cancelled; progress sees every tile
    function execute(unet, color, albedo, normal, width, height, progress) {
        return new Promise((resolve) => {
            const stop = unet.tileExecute({
                color: { data: color, width, height },
                ...(albedo ? {
                    albedo: { data: albedo, width, height },
                    normal: { data: normal, width, height },
                } : {}),
                progress,
                done(output) {
                    abort = null;
                    resolve(output.data);
                },
            });

            abort = () => {
                stop();
                resolve(null);
            };
        });
    }

    return {
        unavailableReason,

        // color: premultiplied linear RGBA floats; albedo and normal: RGBA bytes, or both null.
        // Resolves with denoised premultiplied RGBA floats of the same size, or null if cancelled.
        // onProgress(image, done, total), if given, gets the traced image with every finished
        // tile denoised in it - the same array each time, so it is read before the next tile.
        // options.patience: see loadUNet; options.wanted(): asked once the weights are there,
        // false resolves null - the image they were awaited for may be gone by then.
        denoise(color, albedo, normal, width, height, onProgress, options = {}) {
            const kind = albedo ? 'aux' : 'plain';
            const run = (unet) => Promise.resolve(unet).then(() => {
                const field = (unet._modelSpec && unet._modelSpec.receptiveField)
                    || FALLBACK_RECEPTIVE_FIELD;
                const size = paddedSize(width, height, field);
                const rgb = new Float32Array(width * height * 4);
                let fractionalAlpha = 0;

                for (let i = 0; i < width * height * 4; i += 4) {
                    // a single non-finite input poisons the exposure of its whole tile
                    rgb[i] = Number.isFinite(color[i]) ? Math.max(color[i], 0) : 0;
                    rgb[i + 1] = Number.isFinite(color[i + 1]) ? Math.max(color[i + 1], 0) : 0;
                    rgb[i + 2] = Number.isFinite(color[i + 2]) ? Math.max(color[i + 2], 0) : 0;
                    rgb[i + 3] = 1;

                    if (color[i + 3] > 0.02 && color[i + 3] < 0.98) {
                        fractionalAlpha++;
                    }
                }

                const pw = size.width;
                const ph = size.height;
                let progress;

                if (onProgress) {
                    const preview = new Float32Array(width * height * 4);

                    for (let i = 0; i < width * height * 4; i += 4) {
                        preview[i] = rgb[i];
                        preview[i + 1] = rgb[i + 1];
                        preview[i + 2] = rgb[i + 2];
                        preview[i + 3] = Number.isFinite(color[i + 3])
                            ? Math.min(Math.max(color[i + 3], 0), 1) : 0;
                    }

                    // the tile is in padded coordinates; only its part inside the image is shown
                    progress = (output, tileData, tile, index, total) => {
                        const x1 = Math.min(tile.x + tile.width, width);
                        const y1 = Math.min(tile.y + tile.height, height);

                        for (let y = tile.y; y < y1; y++) {
                            for (let x = tile.x; x < x1; x++) {
                                const from = (y * pw + x) * 4;
                                const to = (y * width + x) * 4;

                                preview[to] = output.data[from];
                                preview[to + 1] = output.data[from + 1];
                                preview[to + 2] = output.data[from + 2];
                            }
                        }

                        onProgress(preview, index + 1, total);
                    };
                }

                const paddedAlbedo = albedo ? pad(albedo, width, height, pw, ph, Uint8ClampedArray) : null;
                const paddedNormal = normal ? pad(normal, width, height, pw, ph, Uint8ClampedArray) : null;

                return execute(
                    unet,
                    pad(rgb, width, height, pw, ph, Float32Array),
                    paddedAlbedo,
                    paddedNormal,
                    pw,
                    ph,
                    progress,
                ).then((denoised) => {
                    if (denoised === null) {
                        return null;
                    }

                    const out = crop(denoised, pw, width, height);

                    // Coverage is traced too - a medium thins out stochastically - so where it
                    // is fractional its grain is denoised the same way as the colour's.
                    if (fractionalAlpha < width * height * 0.001) {
                        for (let i = 3; i < width * height * 4; i += 4) {
                            out[i] = Math.min(Math.max(color[i], 0), 1);
                        }

                        return out;
                    }

                    const alpha = new Float32Array(width * height * 4);

                    for (let i = 0; i < width * height * 4; i += 4) {
                        const a = Number.isFinite(color[i + 3]) ? Math.min(Math.max(color[i + 3], 0), 1) : 0;

                        alpha[i] = a;
                        alpha[i + 1] = a;
                        alpha[i + 2] = a;
                        alpha[i + 3] = 1;
                    }

                    return execute(
                        unet,
                        pad(alpha, width, height, pw, ph, Float32Array),
                        paddedAlbedo,
                        paddedNormal,
                        pw,
                        ph,
                    ).then((denoisedAlpha) => {
                        if (denoisedAlpha === null) {
                            return null;
                        }

                        const a = crop(denoisedAlpha, pw, width, height);

                        for (let i = 0; i < width * height * 4; i += 4) {
                            out[i + 3] = Math.min(Math.max(a[i], 0), 1);
                        }

                        return out;
                    });
                });
            });

            // the weights are awaited outside the queue: a pass waiting for a busy kernel must
            // not hold back one that will not wait
            return loadUNet(kind, options.patience === undefined ? null : options.patience).then((unet) => {
                if (options.wanted && !options.wanted()) {
                    return null;
                }

                const result = queue.then(() => run(unet));

                // a failed pass must not stall the next one
                queue = result.catch(() => null);

                return result;
            });
        },

        // whether a network is built: a pass with it starts at once
        isLoaded() {
            return Object.keys(loaded).length > 0;
        },

        hasWeights(kind) {
            return arrived[kind] === true;
        },

        // whether the weights come from something that may keep them for long
        weightsMayBeLate() {
            return oidnWeightsSource.mayBeLate();
        },

        // resolves once the weights file of that network is there or the patience ran out,
        // whichever is first; nothing is built
        preload(kind, patience = null) {
            const file = oidnWeightsSource.read(MODELS[kind]).then((weights) => {
                arrived[kind] = arrived[kind] || weights !== null;
            });

            if (patience === null) {
                return file;
            }

            return new Promise((resolve) => {
                const timer = setTimeout(resolve, patience);

                file.then(() => {
                    clearTimeout(timer);
                    resolve();
                });
            });
        },

        cancel() {
            if (abort !== null) {
                abort();
                abort = null;
            }
        },
    };
};

module.exports.paddedSize = paddedSize;
