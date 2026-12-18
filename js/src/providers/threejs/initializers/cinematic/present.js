const THREE = require('three');
const error = require('../../../../core/lib/Error').error;
const getSSAAChunkedRender = require('../../helpers/SSAAChunkedRender');
const { unpremultiply } = require('../../helpers/SSAAChunkedRender');
const alignAxesCamera = require('../../helpers/alignAxesCamera');
const { readTarget } = require('../../helpers/gpu');
const { windowDepth } = require('../../helpers/nodes');
const { placeholder } = require('../passes/blit');
const cinematic = require('./index');
const createOIDN = require('./oidn');

const {
    Fn, If, Discard, vec4, uniform, texture, mix, screenUV, positionView,
} = THREE.TSL;

function quadMaterial(fragment, blending) {
    const material = new THREE.NodeMaterial();

    material.fragmentNode = fragment;
    material.depthTest = false;
    material.depthWrite = false;
    material.premultipliedAlpha = false;

    if (blending) {
        material.transparent = true;
        material.blending = THREE.CustomBlending;
        material.blendEquation = THREE.AddEquation;
        material.blendEquationAlpha = THREE.AddEquation;
        Object.assign(material, blending);
    } else {
        material.blending = THREE.NoBlending;
    }

    return material;
}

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
                    lastProxyScene = proxyScene;
                    renderCinematicVolumeLayer(proxyScene, width, height);
                },

                // the accumulation reaches the canvas only via the shared compose/tone blit
                presentFrame: presentCinematic,

                onConverged() {
                    denoiseConverged();
                },

                onError(e) {
                    error('Cinematic Error', `The cinematic renderer failed: ${e.message}.`, false);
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

    // --- cinematic volume hybrid ---
    // MIPs and volumes the tracer did not take over stay out of the BVH: they march from the
    // camera to the first traced hit (proxy-scene depth, through the peel segment nodes) and
    // composite premultiplied over the accumulation, before the tone curve.
    const cinematicVolume = { depth: null, layer: null, active: false };
    let composeTarget = null;
    let oidn = null;
    // the last denoised accumulation, valid while the tracer still holds that accumulation
    let denoised = null;
    // the accumulation key of the pass in flight
    let denoising = null;
    // the scene the tracer was handed: the auxiliary buffers have to see the same geometry
    let lastProxyScene = null;
    const oidnWarnings = {};

    // the proxy scene's window depth, what the segment bounds read
    const proxyDepthMaterial = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide });

    proxyDepthMaterial.outputNode = vec4(windowDepth(positionView.z), 0.0, 0.0, 1.0);
    proxyDepthMaterial.blending = THREE.NoBlending;
    // an override inherits the object's `transparent`: no back-then-front pair for a depth
    proxyDepthMaterial.forceSinglePass = true;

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

    // the lens views of the denoiser's albedo and normals, averaged on the GPU: one view at a
    // time added in with weight 1/views, then quantised to bytes in one copy and read back once.
    // Summing them in JS cost a readback and a pass over every pixel per view - 256 of each at
    // 128 views, gigabytes of typed arrays at 8K, enough to take the page down.
    const auxNodes = { source: texture(placeholder), weight: uniform(1.0) };
    const auxAccumulateQuad = new THREE.QuadMesh(quadMaterial(
        auxNodes.source.sample(screenUV).mul(auxNodes.weight),
        {
            blendSrc: THREE.OneFactor,
            blendDst: THREE.OneFactor,
            blendSrcAlpha: THREE.OneFactor,
            blendDstAlpha: THREE.OneFactor,
        },
    ));
    const auxCopyQuad = new THREE.QuadMesh(quadMaterial(auxNodes.source.sample(screenUV), null));

    function ensureCinematicVolumeTargets(width, height) {
        if (cinematicVolume.depth !== null
            && cinematicVolume.depth.width === width
            && cinematicVolume.depth.height === height) {
            return;
        }

        if (cinematicVolume.depth !== null) {
            cinematicVolume.depth.dispose();
            cinematicVolume.layer.dispose();
        }

        cinematicVolume.depth = new THREE.RenderTarget(width, height, {
            minFilter: THREE.NearestFilter,
            magFilter: THREE.NearestFilter,
            format: THREE.RedFormat,
            type: THREE.FloatType,
        });
        cinematicVolume.layer = new THREE.RenderTarget(width, height, {
            minFilter: THREE.NearestFilter,
            magFilter: THREE.NearestFilter,
            type: THREE.HalfFloatType,
            depthBuffer: false,
        });
    }

    // marches volumes/MIPs into the layer target, cut at proxy-scene depth; once per accumulation
    function renderCinematicVolumeLayer(proxyScene, width, height) {
        const world = K3D.getWorld();
        const volumeObjects = [];
        // a volume the tracer tracks through is neither marched again nor a depth cut for the rest
        const traced = new Set();
        const tracedProxies = [];

        proxyScene.traverse((node) => {
            if (node.userData.k3dVolumeSource) {
                if (node.userData.k3dVolumeRejected !== true) {
                    traced.add(node.userData.k3dVolumeSource);
                }

                tracedProxies.push(node);
            }
        });

        world.K3DObjects.traverse((obj) => {
            if (obj.visible && obj.userData.k3dVolumeShell && !traced.has(obj)) {
                volumeObjects.push(obj);
            }
        });

        cinematicVolume.active = false;

        if (volumeObjects.length === 0) {
            return false;
        }

        ensureCinematicVolumeTargets(width, height);
        self.camera.updateMatrixWorld();

        // overrideMaterial does not cover scene.background: env colours in the depth read as surfaces
        const savedBackground = proxyScene.background;
        const peel = self.k3dVolumePeel;
        const shown = [];

        // the mutations below are global state the other renderers read - restore on throw
        try {
            proxyScene.background = null;
            tracedProxies.forEach((node) => {
                node.visible = false;
            });

            self.renderer.setRenderTarget(cinematicVolume.depth);
            self.renderer.setClearColor(0xffffff, 1);
            self.renderer.clear(true, true, false);
            proxyScene.overrideMaterial = proxyDepthMaterial;
            self.renderer.render(proxyScene, self.camera);

            peel.segment.value = 1;
            peel.nearTexture.value = null;
            peel.farTexture.value = cinematicVolume.depth.texture;
            peel.invProjection.value.copy(self.camera.projectionMatrixInverse);
            peel.invView.value.copy(self.camera.matrixWorld);

            // leaves only - hiding the K3DObjects group would hide the volumes too
            world.K3DObjects.traverse((obj) => {
                if (obj.visible && obj.material && (!obj.userData.k3dVolumeShell || traced.has(obj))) {
                    obj.visible = false;
                    shown.push(obj);
                }
            });

            self.renderer.setRenderTarget(cinematicVolume.layer);
            self.renderer.setClearColor(0, 0);
            self.renderer.clear(true, false, false);
            self.renderer.render(self.scene, self.camera);
        } finally {
            proxyScene.overrideMaterial = null;
            proxyScene.background = savedBackground;
            tracedProxies.forEach((node) => {
                node.visible = true;
            });
            shown.forEach((obj) => {
                obj.visible = true;
            });
            peel.segment.value = 0;
        }

        cinematicVolume.active = true;

        return true;
    }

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

    // Rasterised views averaged over the lens, so that the guides blur where the trace blurs:
    // sharp albedo under a defocused background makes OIDN draw edges the image does not have.
    const AUX_LENS_SAMPLES = 128;

    // The aperture points of upstream's camera ray (sampleCircle / sampleRegularPolygon), on an
    // R2 sequence instead of random draws, in scene units: the radius is half of the bokeh size.
    function lensSamples(radius, blades, count) {
        const samples = [];
        const g = 1.2207440846057596;
        const a1 = 1 / g;
        const a2 = 1 / (g * g);
        const a3 = 1 / (g * g * g);

        for (let i = 0; i < count; i++) {
            const u = (0.5 + a1 * (i + 1)) % 1;
            const v = (0.5 + a2 * (i + 1)) % 1;
            const w = (0.5 + a3 * (i + 1)) % 1;
            let x;
            let y;

            if (blades >= 3) {
                const step = (2 * Math.PI) / blades;
                const angle1 = step * Math.floor(blades * u);
                const angle2 = angle1 + step;
                let r1 = v;
                let r2 = w;

                if (r1 + r2 > 1) {
                    r1 = 1 - r1;
                    r2 = 1 - r2;
                }

                x = Math.sin(angle1) * r1 + Math.sin(angle2) * r2;
                y = Math.cos(angle1) * r1 + Math.cos(angle2) * r2;
            } else {
                x = Math.cos(2 * Math.PI * u) * Math.sqrt(v);
                y = Math.sin(2 * Math.PI * u) * Math.sqrt(v);
            }

            samples.push([x * radius, y * radius]);
        }

        return samples;
    }

    // The camera moved across the lens by (ox, oy), its frustum sheared so that the plane at the
    // focus distance stays where it was.
    function lensCamera(camera, ox, oy, focus) {
        const lens = camera.clone();
        const right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
        const up = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 1);

        lens.position.addScaledVector(right, ox).addScaledVector(up, oy);
        lens.updateMatrixWorld(true);
        lens.projectionMatrix.copy(camera.projectionMatrix);

        const m = lens.projectionMatrix.elements;

        m[8] -= (m[0] * ox) / focus;
        m[9] -= (m[5] * oy) / focus;
        lens.projectionMatrixInverse.copy(lens.projectionMatrix).invert();
        // three re-derives the projection when the coordinate system differs: keep the shear
        lens.coordinateSystem = camera.coordinateSystem;
        lens.updateProjectionMatrix = () => {};

        return lens;
    }

    // inside a participating medium there is no first surface for albedo and normals to describe
    function hasMedium() {
        const objects = K3D.getWorld().ObjectsListJson;

        return Object.keys(objects).some((id) => {
            const json = objects[id];

            return (json.type === 'Volume' || json.type === 'MIP') && json.visible !== false;
        });
    }

    // Albedo and normals of the first surface, which OIDN uses to keep edges and textures:
    // the scene the tracer was given, rasterised twice with its materials swapped. Rows top-down.
    function renderAuxBuffers(width, height) {
        if (lastProxyScene === null || hasMedium()) {
            return Promise.resolve(null);
        }

        const meshes = [];

        lastProxyScene.traverse((object) => {
            if (object.isMesh && object.material && !Array.isArray(object.material)) {
                meshes.push([object, object.material]);
            }
        });

        const passes = [
            {
                // linear, as the target is not sRGB: OIDN wants albedo in linear [0, 1]
                clear: new THREE.Color(0, 0, 0),
                make: (m) => new THREE.MeshBasicMaterial({
                    color: m.color ? m.color.clone() : new THREE.Color(1, 1, 1),
                    map: m.map || null,
                    vertexColors: Boolean(m.vertexColors),
                    side: m.side,
                    alphaTest: m.alphaTest || 0,
                    toneMapped: false,
                }),
            },
            {
                // n * 0.5 + 0.5 in view space; a pixel with no surface has a zero normal
                clear: new THREE.Color().setRGB(0.5, 0.5, 0.5, THREE.LinearSRGBColorSpace),
                make: (m) => new THREE.MeshNormalMaterial({
                    side: m.side,
                    normalMap: m.normalMap || null,
                    normalScale: m.normalScale ? m.normalScale.clone() : new THREE.Vector2(1, 1),
                    flatShading: Boolean(m.flatShading),
                }),
            },
        ];
        // the lens as the tracer reads it off the camera, millimetres included
        const lens = self.camera;
        const views = (K3D.parameters.cinematicBokehSize || 0.0) > 0.0 && lens.bokehSize > 0.0
            ? lensSamples(lens.bokehSize * 0.5e-3, lens.apertureBlades || 0, AUX_LENS_SAMPLES)
                .map(([ox, oy]) => lensCamera(lens, ox, oy, lens.focusDistance))
            : [self.camera];
        const previousClear = new THREE.Color();
        const previousAlpha = self.renderer.getClearAlpha();
        const background = lastProxyScene.background;
        const target = new THREE.RenderTarget(width, height, {
            minFilter: THREE.NearestFilter,
            magFilter: THREE.NearestFilter,
        });
        // half floats: always blendable, unlike 32-bit, and a 1/128 step stays well inside them
        const sum = views.length > 1 ? new THREE.RenderTarget(width, height, {
            minFilter: THREE.NearestFilter,
            magFilter: THREE.NearestFilter,
            type: THREE.HalfFloatType,
            depthBuffer: false,
        }) : null;
        const out = [];

        self.renderer.getClearColor(previousClear);
        lastProxyScene.background = null;

        function restore() {
            meshes.forEach(([object, material]) => {
                object.material = material;
            });
            lastProxyScene.background = background;
            self.renderer.setClearColor(previousClear, previousAlpha);
            target.dispose();

            if (sum !== null) {
                sum.dispose();
            }
        }

        let chain = Promise.resolve();

        passes.forEach((pass) => {
            chain = chain.then(() => {
                const materials = meshes.map(([object, material]) => {
                    const swapped = pass.make(material);

                    object.material = swapped;

                    return swapped;
                });

                if (sum !== null) {
                    self.renderer.setRenderTarget(sum);
                    self.renderer.setClearColor(0x000000, 0);
                    self.renderer.clear();
                }

                views.forEach((view) => {
                    self.renderer.setRenderTarget(target);
                    self.renderer.setClearColor(pass.clear, 1);
                    self.renderer.clear();
                    self.renderer.render(lastProxyScene, view);

                    if (sum !== null) {
                        auxNodes.source.value = target.texture;
                        auxNodes.weight.value = 1.0 / views.length;
                        self.renderer.setRenderTarget(sum);
                        auxAccumulateQuad.render(self.renderer);
                    }
                });

                if (sum !== null) {
                    // the bytes OIDN takes: the GPU rounds the mean to the nearest level
                    auxNodes.source.value = sum.texture;
                    self.renderer.setRenderTarget(target);
                    auxCopyQuad.render(self.renderer);
                }

                return readTarget(self.renderer, target).then((pixels) => {
                    out.push(new Uint8ClampedArray(pixels.buffer, pixels.byteOffset, pixels.length));
                    materials.forEach((material) => material.dispose());
                });
            });
        });

        return chain.then(() => {
            restore();

            return { albedo: out[0], normal: out[1] };
        }, (e) => {
            restore();
            throw e;
        });
    }

    // resolves with the denoised accumulation as a float texture, or null
    function runOIDN(target, width, height, onProgress) {
        const engine = getOIDN();
        const reason = engine.unavailableReason();

        if (reason !== null) {
            warnOIDN(reason);

            return Promise.resolve(null);
        }

        // read now: the next round overwrites the target
        return readTexture(self.renderer, target.texture, width, height).then((color) => (
            renderAuxBuffers(width, height).then((aux) => {
                const albedo = aux && aux.albedo;
                const normal = aux && aux.normal;

                return engine.denoise(color, albedo, normal, width, height, onProgress);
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
        mode.setHud('cinematic: denoising…');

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

        runOIDN(target, width, height, onProgress).then((result) => {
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
            error('Cinematic Error', `The cinematic renderer cannot start: ${reason}.`, false);

            return Promise.resolve([]);
        }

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
            { type: THREE.FloatType },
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
            const axesHelper = new Uint8ClampedArray(width * height * 4);
            // rows run top-down: the compass sits in the bottom-right corner
            const top = height - rtAxesHelper.height;

            for (let y = 0; y < rtAxesHelper.height; y++) {
                axesHelper.set(
                    result.subarray(y * rtAxesHelper.width * 4, (y + 1) * rtAxesHelper.width * 4),
                    ((top + y) * width + width - rtAxesHelper.width) * 4,
                );
            }
            rtAxesHelper.dispose();

            // the tracer stays pinned to this resolution until released - release on any outcome
            return mode.renderBudget(width, height).then((frame) => {
                if (!((K3D.parameters.cinematicDenoise || 0.0) > 0.0)) {
                    return { frame, denoisedTexture: null };
                }

                return runOIDN(mode.accumulation().target, width, height)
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
            error('Cinematic Error', `The cinematic renderer cannot start: ${reason}.`, false);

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

        // whether the interactive loop has a frame queued
        isRunning() {
            return cinematicMode !== null && cinematicMode.isRunning();
        },
    };
};
