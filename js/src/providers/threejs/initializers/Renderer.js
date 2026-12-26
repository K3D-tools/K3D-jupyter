const THREE = require('three');
const cameraModes = require('../../../core/lib/cameraMode').cameraModes;
const error = require('../../../core/lib/Error').error;
const getSSAAChunkedRender = require('../helpers/SSAAChunkedRender');
const compassLayer = require('../helpers/compassLayer');
const {
    isWebGPU, installPlain3DTextures, installHalfFloatData, accumulationType, setTargetViewport,
} = require('../helpers/gpu');
const { createToneBlit, createPresent } = require('./passes/blit');
const createAO = require('./passes/ao');
const createDepthPeel = require('./passes/depthPeel');
const createCinematicPresenter = require('./cinematic/present');
const { createAODepthMaterial } = require('./passes/ao');
const { recalculateFrustum, setPlane } = require('../helpers/Fn');

const { uniform } = THREE.TSL;

function chooseBackend(K3D) {
    const requested = K3D.parameters.backend || 'auto';

    if (requested === 'webgl2') {
        return 'webgl2';
    }

    if (typeof navigator === 'undefined' || !navigator.gpu) {
        return 'webgl2';
    }

    return 'webgpu';
}

// three's own order, but objects at one distance go by their place in the plot: three takes the
// Object3D id, which a rebuilt object gets anew
function byPlace(a, b) {
    return a.groupOrder - b.groupOrder || a.renderOrder - b.renderOrder;
}

function orderOf(item) {
    let { object } = item;

    while (object && object.k3dOrder === undefined) {
        object = object.parent;
    }

    return object ? object.k3dOrder : 0;
}

function byOrder(a, b) {
    return orderOf(a) - orderOf(b) || a.id - b.id;
}

/**
 * Renderer initializer for Three.js library
 * @this K3D.Core world
 * @method Renderer
 * @memberof K3D.Providers.ThreeJS.Initializers
 * @param {Object} K3D current K3D instance
 */
module.exports = function (K3D) {
    const self = this;
    let renderingPromise = null;
    const canvas = document.createElement('canvas');
    // headless Chrome loses the WebGPU device on the first canvas present without a GPU; every
    // frame there is read from a target anyway
    const headless = typeof window !== 'undefined' && typeof window.headlessK3D !== 'undefined';
    const toneMappingMode = uniform(0, 'int');
    const cameras = [];
    const drawingBufferSize = new THREE.Vector2();
    const cssSize = new THREE.Vector2();
    // the frame is composed off screen and copied to the canvas: WebGPU has no
    // preserveDrawingBuffer, and strips rendered in separate tasks must survive presentation
    let frameTarget = null;
    // three bakes tone mapping into the output pass only; the whole pipeline composes through
    // targets, so the curve is a blit of its own
    let toneTarget = null;
    const toneBlit = createToneBlit(toneMappingMode);
    const present = createPresent();
    const backend = chooseBackend(K3D);
    // the advanced renderer's ambient occlusion
    const ao = createAO(K3D, self);

    K3D.createAODepthMaterial = createAODepthMaterial;

    const depthPeel = createDepthPeel(K3D, self, { toneMappingMode, aoState: ao.state });

    // On WebGPU the precision log depth is asked for comes from a reversed float buffer: log depth
    // writes depth in every fragment shader, which turns early-z off.
    const reversedDepth = backend === 'webgpu' && K3D.parameters.logarithmicDepthBuffer === true;

    self.renderer = new THREE.WebGPURenderer({
        canvas,
        alpha: true,
        // MSAA lives on frameTarget; the canvas only receives a copy
        antialias: false,
        logarithmicDepthBuffer: K3D.parameters.logarithmicDepthBuffer && !reversedDepth,
        reversedDepthBuffer: reversedDepth,
        forceWebGL: backend === 'webgl2',
        powerPreference: 'high-performance',
    });

    // K3D composites its own render targets, so the encode would land only on part of the
    // pipeline - keep it linear
    self.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    self.renderer.toneMapping = THREE.NoToneMapping;
    self.renderer.setClearColor(0, 0);
    self.renderer.autoClear = false;

    self.renderer.setOpaqueSort((a, b) => byPlace(a, b) || a.z - b.z || byOrder(a, b));
    self.renderer.setTransparentSort((a, b) => byPlace(a, b) || b.z - a.z || byOrder(a, b));

    self.renderer.onDeviceLost = function (info) {
        K3D.disable();
        error('GPU Error', `Device lost: ${info && info.message}. Run the cell again to draw the plot.`, true);
    };

    // three asks for the default limits; a volume upload stages through a buffer the size
    // of the texture, and the default maxBufferSize (256 MB) stops at 400^3 floats
    const limits = backend === 'webgpu'
        ? navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }).then((adapter) => {
            if (adapter && self.renderer.backend.parameters) {
                self.renderer.backend.parameters.requiredLimits = {
                    maxBufferSize: adapter.limits.maxBufferSize,
                    maxTextureDimension2D: adapter.limits.maxTextureDimension2D,
                    maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
                };
            }
        }, () => {})
        : Promise.resolve();

    // render() and clear() throw until init() settles; everything that touches the GPU
    // waits for this
    self.ready = limits.then(() => self.renderer.init()).then(() => {
        const gpuBackend = isWebGPU(self.renderer) ? 'webgpu' : 'webgl2';
        const info = {
            backend: gpuBackend,
            vendor: null,
            renderer: null,
            unmaskedVendor: null,
            unmaskedRenderer: null,
            isFallbackAdapter: null,
            maxTextureSize: null,
            maxTexture3DSize: null,
            features: [],
        };

        if (gpuBackend === 'webgpu') {
            installPlain3DTextures(self.renderer);
            installHalfFloatData(self.renderer);

            const { device } = self.renderer.backend;
            const adapterInfo = (self.renderer.backend.adapter && self.renderer.backend.adapter.info)
                || device.adapterInfo || {};

            info.vendor = adapterInfo.vendor || null;
            info.renderer = adapterInfo.architecture || adapterInfo.description || null;
            info.unmaskedVendor = info.vendor;
            info.unmaskedRenderer = [adapterInfo.vendor, adapterInfo.architecture, adapterInfo.description]
                .filter(Boolean).join(' ') || null;
            info.isFallbackAdapter = Boolean(adapterInfo.isFallbackAdapter);
            info.maxTextureSize = device.limits.maxTextureDimension2D;
            info.maxTexture3DSize = device.limits.maxTextureDimension3D;
            info.features = [...device.features];
        } else {
            const { gl } = self.renderer.backend;
            const debugInfo = gl.getExtension('WEBGL_debug_renderer_info');

            info.vendor = gl.getParameter(gl.VENDOR);
            info.renderer = gl.getParameter(gl.RENDERER);
            info.unmaskedVendor = debugInfo ? gl.getParameter(debugInfo.UNMASKED_VENDOR_WEBGL) : null;
            info.unmaskedRenderer = debugInfo ? gl.getParameter(debugInfo.UNMASKED_RENDERER_WEBGL) : null;
            info.maxTextureSize = gl.getParameter(gl.MAX_TEXTURE_SIZE);
            info.maxTexture3DSize = gl.getParameter(gl.MAX_3D_TEXTURE_SIZE);
        }

        // kept rather than only logged: a container that falls back to software rendering says
        // so nowhere else, and from Python the console is out of reach
        K3D.gpuInfo = info;
        K3D.glInfo = info;

        console.log(`K3D: ${gpuBackend} (${info.unmaskedRenderer || info.renderer})`);
    }, (e) => {
        error('GPU Error', `Neither WebGPU nor WebGL2 could start: ${e && e.message}`, true);
        throw e;
    });

    function ensureFrameTarget() {
        self.renderer.getDrawingBufferSize(drawingBufferSize);

        const width = Math.max(1, drawingBufferSize.x);
        const height = Math.max(1, drawingBufferSize.y);

        if (frameTarget !== null && frameTarget.width === width && frameTarget.height === height) {
            return frameTarget;
        }

        if (frameTarget !== null) {
            frameTarget.dispose();
        }

        frameTarget = new THREE.RenderTarget(width, height, {
            samples: K3D.parameters.antialias > 0 ? 4 : 0,
            depthBuffer: true,
        });
        // nothing reads this depth back, and its resolve costs ANGLE on D3D11 4 ms per pass at 1280x720
        frameTarget.resolveDepthBuffer = false;

        return frameTarget;
    }

    // K3D's viewports are in CSS pixels from the bottom-left, as WebGL had them
    function frameViewport(x, y, width, height) {
        const ratio = self.renderer.getPixelRatio();

        setTargetViewport(
            frameTarget,
            Math.round(x * ratio),
            Math.round(y * ratio),
            Math.round(width * ratio),
            Math.round(height * ratio),
        );
    }

    function presentFrame() {
        if (headless || frameTarget === null) {
            return;
        }

        self.renderer.setRenderTarget(null);
        self.renderer.getSize(cssSize);
        self.renderer.setViewport(0, 0, cssSize.x, cssSize.y);
        present.source.value = frameTarget.texture;
        present.quad.render(self.renderer);
    }

    function applyClippingPlanes() {
        self.K3DObjects.clippingPlanes = K3D.parameters.clippingPlanes.map(
            (plane) => setPlane(new THREE.Plane(), plane),
        );
    }

    function directRender(scene, camera, rt) {
        // the plot's lights reach the self-lit shaders in view space: once per frame of the scene
        if (scene === self.scene && self.refreshUserLights) {
            self.refreshUserLights(camera);
        }

        const destination = rt || frameTarget;

        // the tone curve needs the frame in a texture first - render via an
        // intermediate target mirroring the destination, then blit through the curve
        if (toneMappingMode.value !== 0 && scene === self.scene) {
            const { width, height } = destination;

            if (toneTarget === null || toneTarget.width !== width || toneTarget.height !== height) {
                if (toneTarget !== null) {
                    toneTarget.dispose();
                }

                toneTarget = new THREE.RenderTarget(width, height, {
                    minFilter: THREE.NearestFilter,
                    magFilter: THREE.NearestFilter,
                    type: THREE.HalfFloatType,
                });
            }

            toneTarget.viewport.copy(destination.viewport);
            self.renderer.setRenderTarget(toneTarget);
            self.renderer.setClearColor(0, 0);
            self.renderer.autoClear = true;
            self.renderer.render(scene, camera);
            self.renderer.autoClear = false;

            // AO on the linear image, before the curve
            ao.applyOverlay(camera, rt, toneTarget);

            toneBlit.source.value = toneTarget.texture;
            toneBlit.premultiplied.value = 1;

            self.renderer.setRenderTarget(destination);
            toneBlit.quad.render(self.renderer);

            return;
        }

        self.renderer.setRenderTarget(destination);
        self.renderer.render(scene, camera);

        // grid and axes go through directRender too - only the main scene gets AO
        if (scene === self.scene) {
            ao.applyOverlay(camera, rt, destination);
        }
    }

    self.directRender = directRender;
    self.frameTarget = () => frameTarget;

    // everything cinematic past the choice of mode: presentation, compose, OIDN, screenshots
    const cinematicPresenter = createCinematicPresenter(K3D, self, {
        toneBlit,
        directRender,
        ensureFrameTarget,
        frameViewport,
        presentFrame,
    });

    function render() {
        if (K3D.parameters.renderer === 'cinematic') {
            return cinematicPresenter.render();
        }

        // leaving cinematic: an in-flight accumulation would paint over the raster frames
        cinematicPresenter.leave();

        if (cameras.length === 0) {
            for (let i = 0; i < 3; i++) {
                cameras.push(self.camera.clone());
            }
        }

        return new Promise((resolve, reject) => {
            if (K3D.disabling) {
                resolve(null);
                return;
            }

            self.renderer.getSize(cssSize);

            const size = cssSize.clone();

            ensureFrameTarget();

            K3D.refreshGrid();

            self.camera.updateMatrixWorld();

            self.renderer.setRenderTarget(frameTarget);
            frameViewport(0, 0, size.x, size.y);
            self.renderer.setClearColor(0, 0);
            // the clear rides in the grid's pass: on WebGPU a clear() is a pass and a submit
            self.renderer.autoClear = true;
            self.renderer.render(self.gridScene, self.camera);
            self.renderer.autoClear = false;

            applyClippingPlanes();

            // the grid, loaded between two strips, leaves the frustum of the strip: labels are placed by it
            recalculateFrustum(self.camera);
            K3D.dispatch(K3D.events.BEFORE_RENDER);

            ao.compute(size.x, size.y);

            const currentRenderMethod = K3D.parameters.depthPeels > 0 ? depthPeel.render : directRender;

            let p = Promise.resolve();
            const originalControlsEnabledState = self.controls.enabled;

            function renderPass(x, y, width, height, viewport) {
                const chunkWidths = [];

                if (K3D.parameters.renderingSteps > 1) {
                    const s = width / K3D.parameters.renderingSteps;

                    for (let i = 0; i < K3D.parameters.renderingSteps; i++) {
                        const o1 = Math.round(i * s);
                        const o2 = Math.min(Math.round((i + 1) * s), width);
                        chunkWidths.push([o1, o2 - o1]);
                    }
                }

                if (K3D.parameters.renderingSteps > 1) {
                    self.controls.enabled = false;

                    if (self.controls.beforeRender) {
                        p = p.then(() => {
                            self.controls.beforeRender(viewport);

                            if (viewport < 3) {
                                cameras[viewport].copy(self.controls.object, false);
                            }
                        });
                    }

                    chunkWidths.forEach((c) => {
                        p = p.then(() => {
                            // the offset belongs on the rendered camera and subdivides this pass,
                            // which in volumeSides mode is one quadrant
                            const chunkCamera = viewport < 3 ? cameras[viewport] : self.camera;

                            frameViewport(x + c[0], y, c[1], height);
                            chunkCamera.setViewOffset(width, height, c[0], 0, c[1], height);

                            currentRenderMethod(self.scene, chunkCamera);
                            presentFrame();
                        });

                        // one macrotask instead of a fixed 50 ms per chunk
                        p = p.then(() => new Promise((chunkResolve) => {
                            setTimeout(chunkResolve, 0);
                        }));
                    });

                    if (self.controls.afterRender) {
                        p = p.then(() => {
                            self.controls.afterRender(viewport);
                        });
                    }
                } else {
                    p = p.then(() => {
                        if (self.controls.beforeRender) {
                            self.controls.beforeRender(viewport);

                            if (viewport < 3) {
                                cameras[viewport].copy(self.controls.object, false);
                            }
                        }

                        frameViewport(x, y, width, height);

                        if (viewport < 3) {
                            currentRenderMethod(self.scene, cameras[viewport]);
                        } else {
                            currentRenderMethod(self.scene, self.camera);
                        }

                        if (self.controls.afterRender) {
                            self.controls.afterRender(viewport);
                        }
                    });
                }
            }

            if (K3D.parameters.cameraMode === cameraModes.volumeSides) {
                renderPass(0, size.y / 2, size.x / 2, size.y / 2, 0);
                renderPass(0, 0, size.x / 2, size.y / 2, 1);
                renderPass(size.x / 2, size.y / 2, size.x / 2, size.y / 2, 2);
                renderPass(size.x / 2, 0, size.x / 2, size.y / 2, 3);
            } else {
                renderPass(0, 0, size.x, size.y);
            }

            p = p.then(() => {
                self.controls.enabled = originalControlsEnabledState;

                // the compass is an overlay outside K3DObjects, so the clipping planes miss it
                self.renderer.setRenderTarget(frameTarget);
                frameViewport(
                    size.x - self.axesHelper.width,
                    0,
                    self.axesHelper.width,
                    self.axesHelper.height,
                );
                self.renderer.render(self.axesHelper.scene, self.axesHelper.camera);

                frameViewport(0, 0, size.x, size.y);
                self.camera.clearViewOffset();
                cameras.forEach((camera) => camera.clearViewOffset());

                presentFrame();

                K3D.dispatch(K3D.events.RENDERED);

                resolve(true);
            }).catch((failure) => {
                // a frame that threw is over: whoever waits for it goes on, and the next one is drawn
                self.controls.enabled = originalControlsEnabledState;
                self.camera.clearViewOffset();
                cameras.forEach((camera) => camera.clearViewOffset());
                reject(failure);
            });
        });
    }

    // NOT renderer.toneMapping: three applies it only in the output pass to the canvas, and
    // screenshots, strips and the peel pipeline all compose through targets. One uniform,
    // zero recompiles.
    self.applyToneMapping = function (name) {
        const map = {
            none: 0,
            agx: 1,
            aces: 2,
        };

        toneMappingMode.value = map[name] || 0;
    };

    function scheduledRender() {
        return self.ready.then(render);
    }

    // in cinematic the unforced render requests of one tick collapse into a single
    // accumulation; headless drops them entirely - there every frame is forced
    let coalescedRender = null;

    this.render = function (force) {
        K3D.labels = [];

        if (K3D.parameters.renderer === 'cinematic' && !force) {
            if (headless) {
                return Promise.resolve(null);
            }

            // the loop restarts itself when the camera moves; aborting it here cancels the
            // frame it has queued, and pointer events arrive right before that frame, so a
            // drag at one event a frame would cancel every frame of it
            if (cinematicPresenter.isRunning()) {
                return Promise.resolve(null);
            }

            // abort now, not when the coalesced render starts: the accumulation is superseded
            cinematicPresenter.abort();

            if (coalescedRender === null) {
                coalescedRender = new Promise((resolve) => {
                    setTimeout(() => {
                        coalescedRender = null;
                        Promise.resolve(self.render(true)).then(resolve);
                    }, 0);
                });
            }

            return coalescedRender;
        }

        // a forced render queues behind an accumulation whose result is already obsolete
        if (force && K3D.parameters.renderer === 'cinematic') {
            cinematicPresenter.abort();
        }

        // an unforced request arriving while a render is in flight is dropped - the caller gets
        // the frame already on its way. A forced one queues behind it instead, never in parallel.
        // clear the queue only while this link is still its tail: clearing it from an older
        // link lets the next unforced request start a second render beside the one in flight.
        // A render that threw clears it too, or the plot would never draw again.
        const queue = (rendered) => {
            const release = () => {
                if (renderingPromise === link) {
                    renderingPromise = null;
                }
            };
            const link = rendered.then(release, (failure) => {
                release();
                throw failure;
            });

            renderingPromise = link;
        };

        if (renderingPromise === null) {
            queue(scheduledRender());

            return renderingPromise;
        }

        if (force) {
            queue(renderingPromise.then(scheduledRender, scheduledRender));
        }

        return renderingPromise;
    };

    // the four views of volumeSides, laid out as on screen, each drawn into a target of its own
    function renderQuadrants(width, height, chunksOf, aaLevel, renderMethod) {
        const image = new Uint8ClampedArray(width * height * 4);
        const camera = self.camera.clone(false);
        const left = Math.floor(width / 2);
        const top = Math.floor(height / 2);
        const quadrants = [
            [0, 0, left, top],
            [0, top, left, height - top],
            [left, 0, width - left, top],
            [left, top, width - left, height - top],
        ];

        return quadrants.reduce((previous, [x, y, w, h], viewport) => previous.then(() => {
            const rt = new THREE.RenderTarget(w, h, { type: accumulationType(self.renderer) });
            const renderView = (scene, shot, target) => {
                const { view } = shot;

                self.controls.beforeRender(viewport);
                shot.copy(self.controls.object, false);
                shot.setViewOffset(
                    view.fullWidth,
                    view.fullHeight,
                    view.offsetX,
                    view.offsetY,
                    view.width,
                    view.height,
                );
                renderMethod(scene, shot, target);
                self.controls.afterRender(viewport);
            };

            return getSSAAChunkedRender(
                self.renderer,
                self.scene,
                camera,
                rt,
                w,
                h,
                chunksOf(h),
                aaLevel,
                renderView,
            ).then((part) => {
                rt.dispose();

                for (let row = 0; row < h; row++) {
                    image.set(part.subarray(row * w * 4, (row + 1) * w * 4), ((y + row) * width + x) * 4);
                }
            });
        }), Promise.resolve()).then(() => image);
    }

    function renderOffScreen(width, height) {
        const chunkCount = Math.max(Math.min(128, K3D.parameters.renderingSteps), 1);
        const aaLevel = Math.max(Math.min(5, K3D.parameters.antialias), 0);
        const renderMethod = K3D.parameters.depthPeels > 0 ? depthPeel.render : directRender;

        self.renderer.getSize(cssSize);

        const scale = Math.max(width / cssSize.x, height / cssSize.y);
        // for the call only: a frame of the screen may come between two chunks
        const currentRenderMethod = (scene, camera, target) => {
            self.pixelScale = scale;
            renderMethod(scene, camera, target);
            self.pixelScale = null;
        };

        const chunksOf = (total) => Array.from({ length: chunkCount }, (unused, i) => {
            const o1 = Math.round((i * total) / chunkCount);
            const o2 = Math.min(Math.round(((i + 1) * total) / chunkCount), total);

            return [o1, o2 - o1];
        });

        // Full height even when chunked: the chunks are selected by scissor, so they share one
        // target and one projection.
        const rt = new THREE.RenderTarget(width, height, {
            type: accumulationType(self.renderer),
        });

        const rtAxesHelper = new THREE.RenderTarget(
            Math.round(self.axesHelper.width * scale),
            Math.round(self.axesHelper.height * scale),
            {
                type: accumulationType(self.renderer),
            },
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

            // the grid is read out before the scene draws over it
            return getSSAAChunkedRender(
                self.renderer,
                self.gridScene,
                self.camera,
                rt,
                width,
                height,
                [[0, height]],
                aaLevel,
                directRender,
            ).then((grid) => {
                applyClippingPlanes();

                self.pixelScale = scale;
                ao.compute(width, height);
                self.pixelScale = null;

                const shot = K3D.parameters.cameraMode === cameraModes.volumeSides
                    ? renderQuadrants(width, height, chunksOf, aaLevel, currentRenderMethod)
                    : getSSAAChunkedRender(
                        self.renderer,
                        self.scene,
                        self.camera,
                        rt,
                        width,
                        height,
                        chunksOf(height),
                        aaLevel,
                        currentRenderMethod,
                    );

                return shot.then((scene) => {
                    rt.dispose();
                    rtAxesHelper.dispose();
                    return [grid, scene, axesHelper];
                });
            });
        });
    }

    // a frame drawn in steps holds the camera and the visibility of its view between them
    function frameFinished() {
        return renderingPromise === null
            ? Promise.resolve() : renderingPromise.then(frameFinished, frameFinished);
    }

    this.renderOffScreen = function (width, height) {
        return self.ready.then(() => {
            const { maxTextureSize: limit } = K3D.gpuInfo;

            if (Math.max(width, height) > limit) {
                throw new Error(`K3D: a ${width}x${height} screenshot is over the ${limit} px this GPU can draw: `
                    + 'lower screenshot_scale');
            }
        }).then(() => (K3D.parameters.renderer === 'cinematic'
            ? cinematicPresenter.offScreen(width, height)
            : frameFinished().then(() => renderOffScreen(width, height))));
    };

    this.disposeGPU = function () {
        [frameTarget, toneTarget].forEach((target) => {
            if (target) {
                target.dispose();
            }
        });
        frameTarget = null;
        toneTarget = null;
        cinematicPresenter.dispose();
        self.renderer.dispose();
    };
};
