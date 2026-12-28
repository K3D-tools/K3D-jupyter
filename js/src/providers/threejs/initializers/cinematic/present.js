const THREE = require('three');
const error = require('../../../../core/lib/Error').error;
const getSSAAChunkedRender = require('../../helpers/SSAAChunkedRender');
const { unpremultiply } = require('../../helpers/SSAAChunkedRender');
const alignAxesCamera = require('../../helpers/alignAxesCamera');
const compassLayer = require('../../helpers/compassLayer');
const { readTarget, accumulationType } = require('../../helpers/gpu');
const { placeholder } = require('../passes/blit');
const cinematic = require('./index');
const createOIDN = require('./oidn');
const createVolumeLayer = require('./volumeLayer');
const createDenoiseGuides = require('./denoiseGuides');
const quadMaterial = require('./quadMaterial');

const {
    Fn, If, Discard, uniform, texture, mix, screenUV,
} = THREE.TSL;

// a texture's pixels, rows top-down: readTarget wants the shape of a render target
function readTexture(renderer, tex, width, height) {
    return readTarget(renderer, { textures: [tex], width, height });
}

/**
 * The cinematic renderer as Renderer.js sees it: what the canvas shows, the raster volume layer,
 * Open Image Denoise, and screenshots. The tracer and its loop live in ./index.js.
 * @param {Object} K3D current K3D instance
 * @param {Object} self the world the Renderer initializer runs on
 * @param {Object} shared resources of the raster pipeline this composes through
 */
module.exports = function createCinematicPresenter(K3D, self, shared) {
    const {
        toneBlit,
        directRender,
        ensureFrameTarget,
        frameViewport,
        presentFrame,
    } = shared;

    // lazy: building the path tracer and its BVH is expensive
    let cinematicMode = null;

    // Where the lens is focused, shown by cutting the scene open there: the volume ray march
    // implements clipping per sample, so the cut face IS the focus plane. Applied around the
    // raster preview only.
    self.focusClipPlanes = function () {
        if (self.focusHelper !== true || K3D.parameters.renderer !== 'cinematic') {
            return null;
        }

        const distance = cinematic.resolveFocusDistance(K3D);
        const forward = new THREE.Vector3(0, 0, -1).applyQuaternion(self.camera.quaternion);

        // keep what is at or beyond the focus distance: dot(forward, p) - (dot(forward, eye) + d) >= 0
        return [new THREE.Plane(
            forward,
            -(forward.dot(self.camera.position) + distance),
        )];
    };

    function drawAxes() {
        const size = new THREE.Vector2();

        self.renderer.getSize(size);
        self.renderer.setRenderTarget(ensureFrameTarget());
        frameViewport(size.x - self.axesHelper.width, 0, self.axesHelper.width, self.axesHelper.height);
        self.renderer.render(self.axesHelper.scene, self.axesHelper.camera);
        frameViewport(0, 0, size.x, size.y);
    }

    function presentCinematic(tex) {
        const target = ensureFrameTarget();
        const size = new THREE.Vector2();

        self.renderer.getSize(size);
        self.renderer.setRenderTarget(target);
        frameViewport(0, 0, size.x, size.y);
        // background_color is a CSS background on the target node: the frame clears to nothing
        self.renderer.setClearColor(0, 0);
        self.renderer.clear();

        composeCinematic(tex, target, target.width, target.height);
        drawAxes();
        presentFrame();
    }

    function getCinematic() {
        if (cinematicMode === null) {
            cinematicMode = cinematic(K3D, self.renderer, {
                // once per accumulation: the volumes march cut at the proxy depth
                prepareOverlay(proxyScene, width, height) {
                    guides.setScene(proxyScene);
                    volumeLayer.render(proxyScene, width, height);
                },

                // the accumulation reaches the canvas only via the shared compose/tone blit
                presentFrame: presentCinematic,

                onConverged() {
                    denoiseConverged();
                },

                onError(e) {
                    if (!K3D.disabling) {
                        error('Cinematic Error', `The cinematic renderer failed: ${e.message}.`, false);
                    }
                },

                // camera in motion: same scene, materials and environment, light transport rasterised
                rasterizePreview() {
                    const target = ensureFrameTarget();
                    const size = new THREE.Vector2();

                    self.renderer.getSize(size);
                    self.renderer.setRenderTarget(target);
                    frameViewport(0, 0, size.x, size.y);
                    self.renderer.setClearColor(0, 0);
                    self.renderer.clear();

                    const focusClip = self.focusClipPlanes();
                    const planes = self.K3DObjects.clippingPlanes;

                    if (focusClip !== null) {
                        self.K3DObjects.clippingPlanes = focusClip;
                    }

                    directRender(self.scene, self.camera);
                    self.K3DObjects.clippingPlanes = planes;

                    drawAxes();
                    presentFrame();
                },
            });
        }

        return cinematicMode;
    }

    // internal hook for determinism and benchmark probes
    K3D.__cinematicSpike = getCinematic;

    // cinematic_denoise changed: on a finished image only the composition changes, so present it
    // again - denoising it first if that has not happened. False: render.
    self.recomposeCinematic = function () {
        if (cinematicMode === null || K3D.parameters.renderer !== 'cinematic') {
            return false;
        }

        const { key, target, converged } = cinematicMode.accumulation();

        if (!converged) {
            return false;
        }

        if ((K3D.parameters.cinematicDenoise || 0.0) > 0.0
            && (denoised === null || denoised.key !== key)) {
            denoiseConverged();

            return true;
        }

        presentCinematic(target.texture);

        return true;
    };

    // a concrete reason, or null; never a silent fallback to another renderer
    self.cinematicUnsupportedReason = function () {
        try {
            return getCinematic().unsupportedReason();
        } catch (e) {
            return e.message || 'cinematic initialization failed';
        }
    };

    // MIPs and volumes the tracer did not take over, marched into a layer of their own
    const volumeLayer = createVolumeLayer(K3D, self);
    const cinematicVolume = volumeLayer.targets;
    // albedo and normals for Open Image Denoise
    const guides = createDenoiseGuides(K3D, self);
    let composeTarget = null;
    let refusalShown = false;
    let oidn = null;
    // the last denoised accumulation, valid while the tracer still holds that accumulation
    let denoised = null;
    // the accumulation key of the pass in flight
    let denoising = null;
    const oidnWarnings = {};

    // cinematic_denoise below 1: the traced and the denoised image, mixed in linear space
    const mixNodes = { raw: texture(placeholder), denoised: texture(placeholder), amount: uniform(1.0) };
    const denoiseMixQuad = new THREE.QuadMesh(quadMaterial(
        mix(mixNodes.raw.sample(screenUV), mixNodes.denoised.sample(screenUV), mixNodes.amount),
        null,
    ));
    let denoiseMixTarget = null;

    // a premultiplied layer copied verbatim over what is there
    const rawNodes = { source: texture(placeholder) };
    const rawBlitQuad = new THREE.QuadMesh(quadMaterial(Fn(() => {
        const color = rawNodes.source.sample(screenUV).toVar();

        If(color.a.equal(0.0), () => {
            Discard();
        });

        return color;
    })(), {
        blendSrc: THREE.OneFactor,
        blendDst: THREE.OneMinusSrcAlphaFactor,
        blendSrcAlpha: THREE.OneFactor,
        blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
    }));

    // how long an image nobody in the kernel waits for (the Screenshot button) waits for the weights
    const WEIGHTS_PATIENCE = 10000;

    function warnOIDN(reason) {
        if (!oidnWarnings[reason]) {
            oidnWarnings[reason] = true;

            console.warn(`K3D cinematic: the image is shown without denoising - ${reason}.`);
        }
    }

    function getOIDN() {
        if (oidn === null) {
            oidn = createOIDN();
        }

        return oidn;
    }

    // resolves with the denoised accumulation as a float texture, or null
    // options: patience and wanted of oidn.denoise; notice says a failure in the plot as well
    function runOIDN(target, width, height, onProgress, options = {}) {
        const engine = getOIDN();
        const reason = engine.unavailableReason();

        if (reason !== null) {
            warnOIDN(reason);

            return Promise.resolve(null);
        }

        // read now: the next round overwrites the target
        return readTexture(self.renderer, target.texture, width, height).then((color) => (
            guides.render(width, height).then((aux) => {
                const albedo = aux && aux.albedo;
                const normal = aux && aux.normal;

                return engine.denoise(color, albedo, normal, width, height, onProgress, options);
            })
        )).then((pixels) => {
            if (pixels === null) {
                return null;
            }

            const result = new THREE.DataTexture(pixels, width, height, THREE.RGBAFormat, THREE.FloatType);

            result.minFilter = THREE.NearestFilter;
            result.magFilter = THREE.NearestFilter;
            result.needsUpdate = true;

            return result;
        }, (e) => {
            warnOIDN(e.message || String(e));

            if (options.notice) {
                error('Cinematic Error', `This image is not denoised: ${e.message || e}.`, false);
            }

            return null;
        });
    }

    function replaceDenoised(next) {
        if (denoised !== null) {
            denoised.texture.dispose();
        }

        denoised = next;
    }

    // the interactive loop reached its budget: denoise what it shows, then show that instead
    function denoiseConverged() {
        if (!((K3D.parameters.cinematicDenoise || 0.0) > 0.0)) {
            return;
        }

        const mode = getCinematic();
        const { key, target } = mode.accumulation();

        if ((denoised !== null && denoised.key === key && !denoised.partial) || denoising === key) {
            return;
        }

        if (denoising !== null) {
            getOIDN().cancel();
        }

        denoising = key;
        mode.setHud(getOIDN().isLoaded() ? 'cinematic: denoising…'
            : 'cinematic: waiting for the denoiser (a busy kernel sends it once it is free)…');

        const { width, height } = target;
        let preview = null;

        // every finished tile is shown as it lands, over the traced image
        function onProgress(pixels, done, total) {
            if (mode.accumulation().key !== key) {
                return;
            }

            if (preview === null) {
                preview = new THREE.DataTexture(pixels, width, height, THREE.RGBAFormat, THREE.FloatType);
                preview.minFilter = THREE.NearestFilter;
                preview.magFilter = THREE.NearestFilter;
                replaceDenoised({
                    key, texture: preview, width, height, partial: true,
                });
            }

            preview.needsUpdate = true;
            mode.setHud(`cinematic: denoising ${done} / ${total}`);
            presentCinematic(target.texture);
        }

        // moved on while the weights were on their way: that image is not denoised any more
        runOIDN(target, width, height, onProgress, { wanted: () => denoising === key }).then((result) => {
            if (denoising === key) {
                denoising = null;
            }

            if (result === null || mode.accumulation().key !== key) {
                if (result !== null) {
                    result.dispose();
                }

                return;
            }

            replaceDenoised({
                key, texture: result, width, height,
            });
            mode.setHud(null);
            presentCinematic(target.texture);
        });
    }

    // The one place the traced image can be filtered: after the accumulation, before tone
    // mapping, and on the path both the canvas and the screenshot go through.
    function denoiseCinematic(ptTexture, width, height, override) {
        const strength = K3D.parameters.cinematicDenoise || 0.0;

        // zero is off, and the only value that leaves the traced image exactly as it was
        if (!(strength > 0.0)) {
            return ptTexture;
        }

        let tex = override || null;

        if (tex === null && denoised !== null && denoised.width === width
            && denoised.height === height && getCinematic().accumulation().key === denoised.key) {
            tex = denoised.texture;
        }

        // still accumulating, or nothing to denoise with: the trace as it is
        if (tex === null) {
            return ptTexture;
        }

        if (strength >= 1.0) {
            return tex;
        }

        if (denoiseMixTarget === null || denoiseMixTarget.width !== width
            || denoiseMixTarget.height !== height) {
            if (denoiseMixTarget !== null) {
                denoiseMixTarget.dispose();
            }

            denoiseMixTarget = new THREE.RenderTarget(width, height, {
                minFilter: THREE.NearestFilter,
                magFilter: THREE.NearestFilter,
                type: THREE.FloatType,
                depthBuffer: false,
            });
        }

        mixNodes.raw.value = ptTexture;
        mixNodes.denoised.value = tex;
        mixNodes.amount.value = strength;

        self.renderer.setRenderTarget(denoiseMixTarget);
        denoiseMixQuad.render(self.renderer);

        return denoiseMixTarget.texture;
    }

    // compose accumulation and volume layer in linear space, then exactly one tone curve
    function composeCinematic(rawTexture, rt, width, height, denoisedTexture) {
        const ptTexture = denoiseCinematic(rawTexture, width, height, denoisedTexture);

        if (!cinematicVolume.active
            || cinematicVolume.layer.width !== width || cinematicVolume.layer.height !== height) {
            // the tracer accumulates coverage-weighted colour: premultiplied, coverage in alpha
            toneBlit.source.value = ptTexture;
            toneBlit.premultiplied.value = 1;

            self.renderer.setRenderTarget(rt);
            toneBlit.quad.render(self.renderer);

            return;
        }

        if (composeTarget === null || composeTarget.width !== width || composeTarget.height !== height) {
            if (composeTarget !== null) {
                composeTarget.dispose();
            }

            composeTarget = new THREE.RenderTarget(width, height, {
                minFilter: THREE.NearestFilter,
                magFilter: THREE.NearestFilter,
                type: THREE.HalfFloatType,
                depthBuffer: false,
            });
        }

        self.renderer.setRenderTarget(composeTarget);
        self.renderer.setClearColor(0, 0);
        self.renderer.clear(true, false, false);

        // the trace and the layer (ordinary blending) are both premultiplied
        rawNodes.source.value = ptTexture;
        rawBlitQuad.render(self.renderer);

        rawNodes.source.value = cinematicVolume.layer.texture;
        rawBlitQuad.render(self.renderer);

        toneBlit.source.value = composeTarget.texture;
        toneBlit.premultiplied.value = 1;

        self.renderer.setRenderTarget(rt);
        toneBlit.quad.render(self.renderer);
    }

    // accumulates the sample budget at the target resolution, tone-maps through the shared blit
    // and reads back. No grid layer - the environment dome is the background.
    function cinematicOffScreen(width, height) {
        const reason = self.cinematicUnsupportedReason();

        if (reason !== null) {
            return Promise.reject(new Error(`The cinematic renderer cannot start: ${reason}.`));
        }

        // A kernel that asked for the image reads it after it has sent the weights, so those are
        // waited for however long its cell runs; anyone else gets the image without after a while,
        // and is told. Waited for before the tracer is taken: a kernel that is gone holds nothing.
        // A page that fetches the weights itself waits for its own fetch, as it always has.
        const patience = K3D.kernelWaits > 0 || !getOIDN().weightsMayBeLate() ? null : WEIGHTS_PATIENCE;

        const kind = guides.hasSurface() ? 'aux' : 'plain';

        if ((K3D.parameters.cinematicDenoise || 0.0) > 0.0 && getOIDN().unavailableReason() === null
            && getOIDN().weightsMayBeLate() && !getOIDN().hasWeights(kind)) {
            return getOIDN().preload(kind, patience)
                .then(() => traceOffScreen(width, height, patience === null ? null : 0));
        }

        return traceOffScreen(width, height, patience);
    }

    function traceOffScreen(width, height, patience) {
        const mode = getCinematic();
        // the interactive loop shares this tracer: left running, it would resize the target
        const resume = mode.isRunning();

        mode.abort();

        const size = new THREE.Vector2();

        // per-frame object work (volume light maps included) hangs off BEFORE_RENDER
        K3D.refreshGrid();
        self.camera.updateMatrixWorld();
        alignAxesCamera(self, K3D);
        K3D.dispatch(K3D.events.BEFORE_RENDER);
        self.renderer.getSize(size);

        const scale = Math.max(width / size.x, height / size.y);
        const aaLevel = Math.max(Math.min(5, K3D.parameters.antialias), 0);
        const rtAxesHelper = new THREE.RenderTarget(
            Math.round(self.axesHelper.width * scale),
            Math.round(self.axesHelper.height * scale),
            { type: accumulationType(self.renderer) },
        );

        return getSSAAChunkedRender(
            self.renderer,
            self.axesHelper.scene,
            self.axesHelper.camera,
            rtAxesHelper,
            rtAxesHelper.width,
            rtAxesHelper.height,
            [[0, rtAxesHelper.height]],
            aaLevel,
            directRender,
        ).then((result) => {
            const axesHelper = compassLayer(result, rtAxesHelper, width, height);
            rtAxesHelper.dispose();

            // the tracer stays pinned to this resolution until released - release on any outcome
            return mode.renderBudget(width, height).then((frame) => {
                if (!((K3D.parameters.cinematicDenoise || 0.0) > 0.0)) {
                    return { frame, denoisedTexture: null };
                }

                return runOIDN(mode.accumulation().target, width, height, undefined, { patience, notice: true })
                    .then((denoisedTexture) => ({ frame, denoisedTexture }));
            }).then(({ frame, denoisedTexture }) => {
                const rt = new THREE.RenderTarget(width, height, {
                    minFilter: THREE.NearestFilter,
                    magFilter: THREE.NearestFilter,
                });

                self.renderer.setRenderTarget(rt);
                self.renderer.setClearColor(0, 0);
                self.renderer.clear();
                composeCinematic(frame.texture, rt, width, height, denoisedTexture);

                return readTarget(self.renderer, rt).then((pixels) => {
                    rt.dispose();

                    if (denoisedTexture !== null) {
                        denoisedTexture.dispose();
                    }

                    return [
                        unpremultiply(new Uint8ClampedArray(pixels.buffer, pixels.byteOffset, pixels.length)),
                        axesHelper,
                    ];
                });
            }).finally(() => {
                mode.releaseFixedSize();

                // nothing is left to keep: the viewport starts a fresh accumulation
                if (resume) {
                    mode.wake();
                }
            });
        });
    }

    // the cinematic branch of Renderer.render()
    function render() {
        const reason = self.cinematicUnsupportedReason();

        if (reason !== null) {
            // stays, and once: nothing else says why the canvas is empty
            if (!refusalShown) {
                refusalShown = true;
                error('Cinematic Error', `The cinematic renderer cannot start: ${reason}.`, true);
            }

            return Promise.resolve(null);
        }

        const mode = getCinematic();

        // DOM overlays reproject here; required before the first frame or they stay stale
        K3D.refreshGrid();
        self.camera.updateMatrixWorld();
        alignAxesCamera(self, K3D);
        K3D.dispatch(K3D.events.BEFORE_RENDER);

        // interactive accumulation runs in its own animation-frame loop: it keeps refining after
        // this returns and dispatches RENDERED itself
        if (typeof window !== 'undefined' && typeof window.headlessK3D === 'undefined') {
            mode.wake();

            return Promise.resolve(null);
        }

        return mode.renderFrame().then((result) => {
            if (!result.stale) {
                K3D.dispatch(K3D.events.RENDERED);
            }

            return result;
        }).catch((e) => {
            error('Cinematic Error', `The cinematic renderer failed: ${e.message}.`, false);

            return null;
        });
    }

    return {
        render,
        offScreen: cinematicOffScreen,

        // leaving cinematic: an in-flight accumulation would paint over the raster frames
        leave() {
            if (cinematicMode !== null) {
                cinematicMode.abort();
                cinematicMode.hideHud();
            }
        },

        abort() {
            if (cinematicMode !== null) {
                cinematicMode.abort();
            }
        },

        dispose() {
            if (cinematicMode !== null) {
                cinematicMode.abort();
                cinematicMode.hideHud();
                cinematicMode.dispose();
                cinematicMode = null;
            }
        },

        // whether the interactive loop has a frame queued
        isRunning() {
            return cinematicMode !== null && cinematicMode.isRunning();
        },
    };
};
