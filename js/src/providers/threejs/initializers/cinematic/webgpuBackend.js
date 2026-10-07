// The path tracer on WebGPU (three-gpu-pathtracer 0.0.26, wavefront). The boundary is the one the
// WebGL backend had: a Scene of Mesh(Standard|Physical)Material and a camera in, sample counts out.
// A sample is no longer one call: one renderSample() is one bounce for frameBudget path slots,
// maxSamples stops every pixel at the budget, and the counts are read back asynchronously.
const THREE = require('three');
const { WebGPUPathTracer } = require('three-gpu-pathtracer/webgpu');
const { isWebGPU } = require('../../helpers/gpu');
const seededRandom = require('./seededRandom');
const createMedium = require('./medium');

// how many tracer rounds between two sample-count readbacks
const COUNT_EVERY = 4;
// rounds queued on the GPU at once: one leaves it idle for the round trip through the JS loop
// after every round, which on a fast GPU is most of the time; more only lengthens the readback
const IN_FLIGHT = 3;
// the shim aims every ray through the focal plane: at 0 that is the eye and the rays turn back
const PINHOLE_FOCUS = 1.0;

module.exports = function createWebGPUBackend(renderer) {
    let tracer = null;
    let medium = null;
    // work the scene handover left in flight (the medium's majorant grid), or null
    let pending = null;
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
    // rounds submitted and not yet finished; drained settles when the next one finishes
    let inFlight = 0;
    let inFlightLimit = IN_FLIGHT;
    let drained = null;
    // renderSample() blits to whatever target is bound; K3D composes from tracer.target itself
    const sink = new THREE.RenderTarget(1, 1);

    function invalidateCounts() {
        epoch += 1;
        counts = { min: 0, max: 0, avg: 0 };
        rounds = 0;
        warming = true;
    }

    function measure() {
        if (measuring !== null) {
            return;
        }

        const at = epoch;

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

    function syncSize() {
        const size = new THREE.Vector2();

        if (fixedSize !== null) {
            tracer.setSize(fixedSize.width, fixedSize.height);

            return;
        }

        renderer.getDrawingBufferSize(size);
        tracer.setSize(
            Math.max(1, Math.ceil(size.x * previewScale)),
            Math.max(1, Math.ceil(size.y * previewScale)),
        );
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
            tracer.setRandom(seededRandom.random);
            medium = createMedium(tracer);

            if (typeof window !== 'undefined') {
                // diagnostic handles for headless probes
                window.__k3dTracer = tracer;
                window.__k3dMedium = medium.params;
                window.__k3dBackendState = () => ({
                    rounds, totalRounds, inFlight, epoch, countsEpoch, counts, measuring: measuring !== null, warming,
                });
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
            let owner = null;

            scene.traverse((node) => {
                if (node.userData.k3dMediumOwner) {
                    owner = node;
                }
            });

            // with no scene.background the tracer bakes the renderer's clear colour and alpha
            // into its backdrop; after an advanced frame that is opaque white
            const clearColor = renderer.getClearColor(new THREE.Color());
            const clearAlpha = renderer.getClearAlpha();

            renderer.setClearColor(0, 0);
            tracer.setScene(scene, camera);
            renderer.setClearColor(clearColor, clearAlpha);
            pending = medium.install(owner && owner.userData.k3dVolume, owner);
            invalidateCounts();
        },

        // resolves when the scene is traceable as it will be traced: the majorant grid of a
        // volume arrives from a readback, and the estimator changes with it
        pending() {
            return pending;
        },

        // geometry BVHs are built synchronously by the tracer; the caller builds on the main thread
        setSceneAsync() {
            return Promise.resolve(false);
        },

        depthOfField() {
            if (!tracer || !tracer.camera) {
                return null;
            }

            const bokehSize = tracer.camera.bokehSize / 1000.0;

            return {
                bokehSize,
                // a pinhole is applied with PINHOLE_FOCUS, asked for as 0
                focusDistance: bokehSize > 0.0 ? tracer.camera.focusDistance : 0.0,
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
            tracer.updateCamera();
            medium.updateCamera(tracer.camera);
            invalidateCounts();

            return true;
        },

        updateCamera() {
            tracer.updateCamera();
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
            tracer.setSize(width, height);
            invalidateCounts();
        },

        releaseFixedSize() {
            fixedSize = null;
            invalidateCounts();
        },

        // coverage-weighted (premultiplied) colour, coverage in alpha, RGBA32F
        targetTexture() {
            return tracer.target;
        },

        targetRenderTarget() {
            if (!tracer) {
                return null;
            }

            const texture = tracer.target;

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

        updateMaterials() {
            tracer.updateMaterials();
            invalidateCounts();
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

            const previous = renderer.getRenderTarget();

            renderer.setRenderTarget(sink);
            // the screenshot path moves the camera without updateCamera: the medium follows it here
            medium.updateCamera(tracer.camera);
            tracer.renderSample();
            renderer.setRenderTarget(previous);

            if (renderer.backend.device) {
                const done = () => {
                    inFlight -= 1;

                    if (drained !== null) {
                        const { resolve } = drained;

                        drained = null;
                        resolve();
                    }
                };

                inFlight += 1;
                renderer.backend.device.queue.onSubmittedWorkDone().then(done, done);
            }

            rounds += 1;
            totalRounds += 1;

            if (rounds % COUNT_EVERY === 0) {
                measure();
            }

            return { samples: countsEpoch === epoch ? counts.min : 0 };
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
            const previous = renderer.getRenderTarget();

            renderer.setRenderTarget(sink);
            medium.updateCamera(tracer.camera);

            for (let i = 0; i < needed; i++) {
                tracer.renderSample();
            }

            renderer.setRenderTarget(previous);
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
            invalidateCounts();
        },

        releaseBVHWorker() {},

        dispose() {
            if (tracer) {
                if (typeof window !== 'undefined' && window.__k3dTracer === tracer) {
                    delete window.__k3dTracer;
                }

                medium.dispose();
                medium = null;
                tracer.dispose();
                tracer = null;
            }

            sink.dispose();
        },
    };
};
