// The path tracer on WebGPU (three-gpu-pathtracer 0.0.30, megakernel). The boundary is the one the
// WebGL backend had: a Scene of Mesh(Standard|Physical)Material and a camera in, sample counts out.
// A sample is no longer one call: one renderSample() traces frameBudget paths, maxSamples stops
// every pixel at the budget, and the counts are read back asynchronously.
const THREE = require('three');
const { WebGPUPathTracer } = require('three-gpu-pathtracer/webgpu');
const {
    GenerateMeshBVHWorker,
} = require('three-mesh-bvh/src/workers/GenerateMeshBVHWorker.js');
const bvhWorkerSource = require('../../../../core/lib/bvhWorkerSource');
const { isWebGPU } = require('../../helpers/gpu');
const createSeededRandom = require('./seededRandom');
const createMedium = require('./medium');

// how many tracer rounds between two sample-count readbacks
const COUNT_EVERY = 4;
// and at least this often, for an adapter that takes a minute over four rounds
const COUNT_MS = 10000;
// rounds queued on the GPU at once: one leaves it idle for the round trip through the JS loop
// after every round, which on a fast GPU is most of the time; more only lengthens the readback
const IN_FLIGHT = 3;
// the shim aims every ray through the focal plane: at 0 that is the eye and the rays turn back.
// PhysicalCamera's own default, so a closed lens is one state whether or not one was ever opened
const PINHOLE_FOCUS = 25;

// requiring the library's worker makes webpack emit its chunk; its module-relative URL resolves in neither bundle
function blobWorkerClass(url) {
    class BlobBVHWorker extends GenerateMeshBVHWorker {}

    BlobBVHWorker.prototype.getWorker = () => new Worker(url);
    BlobBVHWorker.prototype.getFallbackWorker = () => Promise.reject(new Error('the BVH worker chunk did not start'));

    return BlobBVHWorker;
}

module.exports = function createWebGPUBackend(renderer) {
    let tracer = null;
    let medium = null;
    let seededRandom = null;
    // work the scene handover left in flight (the medium's majorant grid), or null
    let pending = null;
    let tracedScene = null;

    // The tracer clamps each path's summed RGB at 3 x clampIndirect (10) against fireflies. A dispersive
    // path carries its wavelength's colour weight, up to ~10 at 450 nm and ~2.3 at 555 nm, so the clamp
    // cut the blue and red samples of bright paths and left the green: a gem lit by a studio HDR came out
    // green. With dispersion in the scene the limit grows by that largest weight, clamping the same
    // fireflies as without it.
    const CLAMP_INDIRECT = 10;
    const DISPERSION_MAX_WEIGHT = 10;
    // The clamp is set for scenes lit by the environment, whose radiance is about one. A plot's own
    // light (k3d.light) is often hundreds: a small softbox seen through glass is a path far over the
    // limit, scaled down to it, and with dispersion scaled down most in the blue and red, which turned
    // the glass green again. The limit grows with the brightest light, so it still takes the
    // fireflies and leaves the lights whole.
    function clampForDispersion(scene) {
        let dispersive = false;
        let brightest = 1.0;

        scene.traverse((node) => {
            const materials = Array.isArray(node.material) ? node.material : [node.material];

            dispersive = dispersive || materials.some((m) => m && m.dispersion > 0 && m.transmission > 0);

            if (node.isLight && !node.isAmbientLight && node.visible) {
                brightest = Math.max(brightest, node.intensity * Math.max(node.color.r, node.color.g, node.color.b));
            }
        });

        const limit = (dispersive ? CLAMP_INDIRECT * DISPERSION_MAX_WEIGHT : CLAMP_INDIRECT) * brightest;

        if (tracer.clampIndirect !== limit) {
            tracer.clampIndirect = limit;
        }
    }

    function mediumOwner(scene) {
        let owner = null;

        scene.traverse((node) => {
            if (node.userData.k3dMediumOwner) {
                owner = node;
            }
        });

        return owner;
    }

    // bumped by everything that discards the accumulation
    let epoch = 0;
    let counts = { min: 0, max: 0, avg: 0 };
    let countsEpoch = -1;
    let measuring = null;
    let rounds = 0;
    // never reset: a probe reads the rate of the loop from it
    let totalRounds = 0;
    // no path has finished since the last reset: the kernels may still be compiling
    let warming = true;
    let fixedSize = null;
    // resolves with the worker class the tracer builds BVHs with, or null; and the blob it runs
    let workerProbe = null;
    let workerUrl = null;

    function bvhWorker() {
        if (workerProbe === null) {
            workerProbe = bvhWorkerSource.read().then((source) => {
                if (source === null) {
                    // a busy kernel answers late as readily as a missing chunk never: ask again next build
                    workerProbe = null;

                    return null;
                }

                workerUrl = URL.createObjectURL(new Blob([source], { type: 'text/javascript' }));

                return blobWorkerClass(workerUrl);
            });
        }

        return workerProbe;
    }

    function releaseBVHWorker() {
        workerProbe = null;

        if (workerUrl !== null) {
            URL.revokeObjectURL(workerUrl);
            workerUrl = null;
        }

        if (tracer) {
            tracer.setBVHWorker(null);
        }
    }
    // rounds submitted and not yet finished; drained settles when the next one finishes
    let inFlight = 0;
    let finished = 0;
    let inFlightLimit = IN_FLIGHT;
    let drained = null;
    let resets = 0;
    // the tracer accumulates into a layered storage texture; K3D composes from an RGBA copy of it
    const accumulation = new THREE.RenderTarget(1, 1, { type: THREE.FloatType, depthBuffer: false });
    // rounds and resets behind the copy, so a present without a new round blits nothing
    let copiedAt = null;

    function accumulated() {
        const stamp = `${epoch}:${totalRounds}:${resets}`;

        if (stamp !== copiedAt) {
            tracer.renderTo(accumulation, { output: 'accumulated' });
            copiedAt = stamp;
        }

        return accumulation.texture;
    }

    function invalidateCounts() {
        epoch += 1;
        counts = { min: 0, max: 0, avg: 0 };
        rounds = 0;
        warming = true;
    }

    function state() {
        return {
            rounds,
            totalRounds,
            inFlight,
            epoch,
            countsEpoch,
            counts,
            measuring: measuring !== null,
            warming,
            kernelsCompiling: Boolean(tracer) && tracer.compiling,
        };
    }

    let measuredAt = 0;

    function measure() {
        if (measuring !== null) {
            return;
        }

        const at = epoch;

        measuredAt = performance.now();
        measuring = tracer.getSampleCountsAsync().then((measured) => {
            measuring = null;

            // a reset since then made the numbers someone else's
            if (at !== epoch) {
                return;
            }

            counts = measured;
            countsEpoch = at;

            if (measured.max > 0) {
                warming = false;
            }
        }, () => {
            measuring = null;
        });
    }

    // below 1 while the camera moves: the accumulation target shrinks and the compose blit
    // stretches it, so a frame costs a fraction of a full one
    let previewScale = 1;
    let previewLatency = 0;

    // The tracer unprojects with z = 0 as the near plane, but the raster gives the camera a
    // reversed projection: every read of the camera by the tracer goes through here.
    function standardDepth(read) {
        const camera = tracer && tracer.camera;

        if (!camera || camera.reversedDepth !== true) {
            return read();
        }

        camera._reversedDepth = false;
        camera.updateProjectionMatrix();

        try {
            return read();
        } finally {
            camera._reversedDepth = true;
            camera.updateProjectionMatrix();
        }
    }

    function syncSize() {
        const size = new THREE.Vector2();

        if (fixedSize !== null) {
            standardDepth(() => tracer.setSize(fixedSize.width, fixedSize.height));

            return;
        }

        renderer.getDrawingBufferSize(size);
        standardDepth(() => tracer.setSize(
            Math.max(1, Math.ceil(size.x * previewScale)),
            Math.max(1, Math.ceil(size.y * previewScale)),
        ));
    }

    // three builds a kernel over several turns, and a scene handed over between two of them left the
    // kernel half old, half new - and unbuildable from then on. Only the GPU's part stays asynchronous
    function buildKernelsInOneTurn() {
        const nodes = renderer._nodes;

        nodes.getForComputeAsync = async (computeNode) => nodes.getForCompute(computeNode);
    }

    return {
        isSupported() {
            return this.unsupportedReason() === null;
        },

        // null when the tracer can run, else the reason - cinematic never silently rasterises
        unsupportedReason() {
            if (!renderer._initialized) {
                return null;
            }

            if (!isWebGPU(renderer)) {
                return 'the path tracer needs WebGPU, and this browser runs the WebGL2 backend';
            }

            return null;
        },

        isReady() {
            return tracer !== null;
        },

        // one volume is tracked through, as a medium the hooks of medium.js add to the tracer
        volumeSupported() {
            return true;
        },

        init() {
            buildKernelsInOneTurn();
            tracer = new WebGPUPathTracer(renderer);
            // one kernel per sample round rather than the wavefront's logic/material/trace chain:
            // on an RTX 4070 the wavefront reached 67 spp/s on a mesh and 59 on a CT volume at
            // 720p, the megakernel 132 and 166, with the same hooks; the WebGL tracer of 3.2.0
            // did 170 and 95 on the same scenes
            tracer.useMegakernel(true);
            tracer.dynamicLowRes = false;
            tracer.minSamples = 0;
            tracer.renderDelay = 0;
            tracer.fadeDuration = 0;
            tracer.synchronizeRenderSize = false;
            // K3D paces the rounds itself (back-pressure below) and composes the image itself
            tracer.adaptiveFrameBudget = false;
            tracer.renderToCanvas = false;
            seededRandom = createSeededRandom();
            tracer.setRandom(seededRandom.random);
            medium = createMedium(tracer);

            if (typeof window !== 'undefined') {
                // diagnostic handles for headless probes
                window.__k3dTracer = tracer;
                window.__k3dMedium = medium.params;
                window.__k3dBackendState = state;
                window.__k3dSetInFlight = (limit) => {
                    inFlightLimit = limit;
                };
            }
        },

        setBounces(bounces) {
            tracer.maxBounces = bounces;
            invalidateCounts();
        },

        setGlossyFilter(factor) {
            tracer.filterGlossyFactor = factor;
            invalidateCounts();
        },

        // null: fresh noise on every accumulation. An integer: the blue-noise offsets drawn from
        // it and the sequence restarted on every reset, so N samples are a pure function of the scene
        setSeed(seed) {
            const pinned = seed !== null && seed !== undefined;

            tracer.stableNoise = pinned;
            seededRandom.setSeed(pinned ? seed : null);
            tracer.reset();
            invalidateCounts();
        },

        previewScale() {
            return previewScale;
        },

        // the size change lands at the next renderSample; the caller resets around it
        setPreviewScale(scale) {
            previewScale = scale;
        },

        // tiles were the WebGL tracer's way of bounding one call; frameBudget bounds it here
        setTiles() {
            return 1;
        },

        setBlendEveryTile() {},

        tileCount() {
            return 1;
        },

        setScene(scene, camera) {
            const owner = mediumOwner(scene);

            tracedScene = scene;
            clampForDispersion(scene);

            // the tracer builds the BVH data asynchronously and renders nothing until it lands
            pending = tracer.setScene(scene, camera).then(() => {
                // the scene handover read the camera as the raster last left it
                standardDepth(() => tracer.updateCamera());

                // with no scene.background the tracer bakes the renderer's clear colour and alpha
                // into its backdrop; after an advanced frame that is opaque white
                this.updateEnvironment();

                const grid = medium.install(owner && owner.userData.k3dVolume, owner);

                invalidateCounts();

                return grid;
            });
            invalidateCounts();
        },

        // resolves when the scene is traceable as it will be traced: the BVH data, and the
        // majorant grid of a volume, which arrives from a readback and changes the estimator
        pending() {
            return pending;
        },

        // Resolves true when the BVHs were built in workers, false when none could start: the
        // caller then builds on the main thread
        setSceneAsync(scene, camera, onProgress) {
            return bvhWorker().then((WorkerClass) => {
                if (WorkerClass === null) {
                    return false;
                }

                const progress = (event) => {
                    if (event.stage === 'building' && onProgress) {
                        onProgress(event.progress);
                    }
                };

                tracer.setBVHWorker(WorkerClass);
                tracer.addEventListener('progress', progress);
                this.setScene(scene, camera);

                return pending.then(() => true, (e) => {
                    if (!/BVH ?Worker|Web Worker|worker chunk/i.test(String(e && e.message))) {
                        throw e;
                    }

                    // a worker that cannot start will not start next time either
                    workerProbe = Promise.resolve(null);
                    tracer.setBVHWorker(null);

                    return false;
                }).finally(() => {
                    // setScene() of a small scene stays a main-thread build
                    if (tracer) {
                        tracer.setBVHWorker(null);
                        tracer.removeEventListener('progress', progress);
                    }
                });
            });
        },

        depthOfField() {
            if (!tracer || !tracer.camera) {
                return null;
            }

            const bokehSize = tracer.camera.bokehSize / 1000.0;

            return {
                bokehSize,
                // a pinhole is applied with PINHOLE_FOCUS, asked for as 0; any other plane is reapplied
                focusDistance: (bokehSize > 0.0 || tracer.camera.focusDistance !== PINHOLE_FOCUS)
                    ? tracer.camera.focusDistance : 0.0,
                apertureBlades: tracer.camera.apertureBlades,
            };
        },

        // the lens lives on the camera (a PhysicalCamera); the shim reads it into the ray
        setDepthOfField(size, distance, blades) {
            if (!tracer || !tracer.camera) {
                return false;
            }

            tracer.camera.bokehSize = size * 1000.0;
            tracer.camera.focusDistance = size > 0.0 ? distance : PINHOLE_FOCUS;
            tracer.camera.apertureBlades = blades >= 3 ? blades : 0;
            standardDepth(() => tracer.updateCamera());
            medium.updateCamera(tracer.camera);
            invalidateCounts();

            return true;
        },

        updateCamera() {
            standardDepth(() => tracer.updateCamera());
            medium.updateCamera(tracer.camera);
            invalidateCounts();
        },

        updateEnvironment() {
            // the backdrop is re-read here too
            const clearColor = renderer.getClearColor(new THREE.Color());
            const clearAlpha = renderer.getClearAlpha();

            renderer.setClearColor(0, 0);
            tracer.updateEnvironment();
            renderer.setClearColor(clearColor, clearAlpha);
            invalidateCounts();
        },

        setFixedSize(width, height) {
            fixedSize = { width, height };
            standardDepth(() => tracer.setSize(width, height));
            invalidateCounts();
        },

        releaseFixedSize() {
            fixedSize = null;
            invalidateCounts();
        },

        // coverage-weighted (premultiplied) colour, coverage in alpha, RGBA32F
        targetTexture() {
            return accumulated();
        },

        targetRenderTarget() {
            if (!tracer) {
                return null;
            }

            const texture = accumulated();

            return { texture, width: texture.width, height: texture.height };
        },

        // equal keys, equal image: epoch moves with every change of what is accumulated
        accumulationKey() {
            return `${epoch}:${countsEpoch === epoch ? counts.min : 0}`;
        },

        sampleCount() {
            return countsEpoch === epoch ? counts.min : 0;
        },

        // what a sample loop should show: whole samples every pixel has reached
        averageSampleCount() {
            return countsEpoch === epoch ? counts.avg : 0;
        },

        // null when traceable right now, or a promise of the volume's majorant grid
        updateMaterials() {
            if (tracedScene) {
                clampForDispersion(tracedScene);
            }
            tracer.updateMaterials();
            invalidateCounts();

            const owner = tracedScene && mediumOwner(tracedScene);

            return owner ? medium.update(owner.userData.k3dVolume) : null;
        },

        // the loop's counters, for an error that has to tell a stalled GPU from a slow one
        state,

        // the tracer's own compile of the kernels, while which a round dispatches nothing
        kernelsCompiling() {
            return Boolean(tracer) && tracer.compiling;
        },

        // no finished path since the reset: the first rounds compile the kernels
        isCompiling() {
            return Boolean(tracer) && warming;
        },

        setBudget(samples) {
            tracer.maxSamples = samples;
        },

        renderSample() {
            // back-pressure: rounds submitted faster than the GPU drains the queue only grow
            // it, and every readback then waits behind all of it
            if (inFlight >= inFlightLimit) {
                return { samples: countsEpoch === epoch ? counts.min : 0 };
            }

            syncSize();
            // the screenshot path moves the camera without updateCamera: the medium follows it here
            medium.updateCamera(tracer.camera);
            tracer.renderSample();

            if (renderer.backend.device) {
                const done = () => {
                    inFlight -= 1;
                    finished += 1;

                    if (drained !== null) {
                        const { resolve } = drained;

                        drained = null;
                        resolve();
                    }
                };

                inFlight += 1;
                renderer.backend.device.queue.onSubmittedWorkDone().then(done, done);
            } else {
                finished += 1;
            }

            rounds += 1;
            totalRounds += 1;

            if (rounds % COUNT_EVERY === 0 || performance.now() - measuredAt > COUNT_MS) {
                measure();
            }

            return { samples: countsEpoch === epoch ? counts.min : 0 };
        },

        // rounds the GPU has finished: the sign of life of an adapter slower than a sample
        finishedRounds() {
            return finished;
        },

        // the frame after a reset while the camera moves: every pixel of the shrunken target gets
        // a whole sample now, past the back-pressure - a frame presented between two resets
        // shows nothing else, and a round at a quarter of the resolution is a fraction of it
        renderPreview(samples) {
            syncSize();

            const size = new THREE.Vector2();

            renderer.getDrawingBufferSize(size);

            const pixels = Math.ceil(size.x * previewScale) * Math.ceil(size.y * previewScale);
            const needed = Math.max(1, Math.ceil(pixels / tracer.frameBudget)) * Math.max(1, samples);

            medium.updateCamera(tracer.camera);

            for (let i = 0; i < needed; i++) {
                tracer.renderSample();
            }
            rounds += needed;
            totalRounds += needed;

            if (renderer.backend.device) {
                // how long the GPU took to finish this frame's rounds: the loop sizes the next
                const submitted = performance.now();

                renderer.backend.device.queue.onSubmittedWorkDone().then(() => {
                    previewLatency = performance.now() - submitted;
                }, () => {});
            }
        },

        // milliseconds from the last preview's submit to its completion, 0 before the first
        previewLatency() {
            return previewLatency;
        },

        // resolves with the counts of the accumulation as it stands, measured after the work queued
        measureAsync() {
            const at = epoch;

            return tracer.getSampleCountsAsync().then((measured) => {
                if (at === epoch) {
                    counts = measured;
                    countsEpoch = at;

                    if (measured.max > 0) {
                        warming = false;
                    }
                }

                return measured;
            });
        },

        // null while another round may be queued; else settles when one finishes. A loop waits
        // on it instead of spinning, which would starve the very callbacks that report it
        idle() {
            if (inFlight < inFlightLimit) {
                return null;
            }

            if (drained === null) {
                let resolve = null;
                const promise = new Promise((r) => {
                    resolve = r;
                });

                drained = { promise, resolve };
            }

            return drained.promise;
        },

        reset() {
            tracer.reset();
            resets += 1;
            invalidateCounts();
        },

        releaseBVHWorker,

        dispose() {
            releaseBVHWorker();

            if (tracer) {
                if (typeof window !== 'undefined' && window.__k3dTracer === tracer) {
                    delete window.__k3dTracer;
                }

                medium.dispose();
                medium = null;
                tracer.dispose();
                tracer = null;
                seededRandom.dispose();
                seededRandom = null;
            }

            accumulation.dispose();
        },
    };
};
