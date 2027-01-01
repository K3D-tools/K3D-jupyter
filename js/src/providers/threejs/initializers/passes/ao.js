const THREE = require('three');
const cameraModes = require('../../../../core/lib/cameraMode').cameraModes;
const {
    aoDepthOutput, createGTAOMaterial, createPoissonDenoiseMaterial, createOverlayMaterial,
} = require('./aoNodes');

const {
    float, max, clamp, uniform, texture, uv,
} = THREE.TSL;

function repeatingTexture(data, size) {
    const texture2d = new THREE.DataTexture(data, size, size);

    texture2d.wrapS = THREE.RepeatWrapping;
    texture2d.wrapT = THREE.RepeatWrapping;
    texture2d.needsUpdate = true;

    return texture2d;
}

// the 5 x 5 magic square three's GTAOShader.js turned the sampling directions by, until r188 dropped it
const MAGIC_SQUARE = [
    9, 3, 22, 16, 15,
    2, 21, 20, 14, 8,
    25, 19, 13, 7, 1,
    18, 12, 6, 5, 24,
    11, 10, 4, 23, 17,
];

function generateMagicSquareNoise() {
    const size = Math.sqrt(MAGIC_SQUARE.length);
    const data = new Uint8Array(MAGIC_SQUARE.length * 4);

    MAGIC_SQUARE.forEach((value, i) => {
        const angle = (2 * Math.PI * value) / MAGIC_SQUARE.length;

        data.set([(Math.cos(angle) * 0.5 + 0.5) * 255, (Math.sin(angle) * 0.5 + 0.5) * 255, 127, 255], i * 4);
    });

    return repeatingTexture(data, size);
}

// The upstream denoiser noise (GTAOPass._generateNoise) comes from Math.random and would
// break bit-identical screenshots - a seeded PRNG (mulberry32) replaces it.
function generateDeterministicNoise(size) {
    const data = new Uint8Array(size * size * 4);
    let state = 0x9e3779b9;

    for (let i = 0; i < data.length; i++) {
        state = (state + 0x6d2b79f5) | 0;
        let t = Math.imul(state ^ (state >>> 15), 1 | state);
        t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
        data[i] = ((t ^ (t >>> 14)) >>> 0) % 256;
    }

    return repeatingTexture(data, size);
}

// the AO prepass override: depth in .r, no marker
function createPrepassMaterial(wireframe) {
    const material = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, wireframe });

    material.outputNode = aoDepthOutput();
    // depth targets carry no alpha for a blend to read
    material.blending = THREE.NoBlending;
    // an override inherits the object's `transparent`: no back-then-front pair for a depth
    material.forceSinglePass = true;

    return material;
}

/**
 * AO prepass depth of a cut-out or glowing mesh; a glow writes 3 + glow to .g, which the
 * overlay spares from darkening. Null when the shared override material will do.
 * @param {THREE.Material} material the mesh's colour material, maps already assigned
 * @param {Object} config the mesh's json
 * @return {THREE.NodeMaterial|null}
 */
function createAODepthMaterial(material, config) {
    const mode = config.alpha_mode || 'opaque';
    // where the alpha of a surface comes from, besides its opacity
    const cut = (mode !== 'opaque' && Boolean(material.map || material.vertexColors))
        || Boolean(material.map && material.map.userData.k3dAlpha);
    const emissive = material.emissive
        ? material.emissive.clone().multiplyScalar(material.emissiveIntensity || 0) : null;
    const glow = emissive !== null && (emissive.r + emissive.g + emissive.b) > 0;

    if (!cut && !glow) {
        return null;
    }

    const depth = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide });

    if (cut) {
        depth.map = material.map;
        depth.vertexColors = material.vertexColors;
        // a blended surface counts as solid from half alpha up, as opacity does for occluders
        depth.alphaTest = mode === 'mask' && typeof (config.alpha_cutoff) !== 'undefined'
            ? config.alpha_cutoff : 0.5;
    }

    let marker;

    if (glow) {
        let glowColor = uniform(emissive);

        if (material.emissiveMap) {
            glowColor = glowColor.mul(texture(material.emissiveMap, uv()).rgb);
        }

        marker = float(3.0).add(clamp(max(glowColor.r, max(glowColor.g, glowColor.b)), 0.0, 1.0));
    }

    depth.outputNode = aoDepthOutput(marker);
    depth.blending = THREE.NoBlending;
    depth.userData.k3dCustomShader = true;

    return depth;
}

// a material whose geometry the plain override cannot reproduce: K3D's own TSL materials
// (ray marchers, billboards, ribbons)
function isCustomShader(material) {
    return Boolean(material && (material.isMeshLineMaterial
        || (material.userData && material.userData.k3dCustomShader)));
}

/**
 * The advanced renderer's ambient occlusion: GTAO over a depth prepass, Poisson-denoised, then
 * multiplied onto the frame (applyOverlay) or onto each peel layer (state, read by depthPeel.js).
 * @param {Object} K3D current K3D instance
 * @param {Object} self the world the Renderer initializer runs on
 */
module.exports = function createAO(K3D, self) {
    const depthMaterial = createPrepassMaterial(false);
    // AO prepass variant for wireframes: the wires occlude, the gaps between them do not
    const depthMaterialWireframe = createPrepassMaterial(true);

    // --- GTAO (advanced renderer only) ---
    // Full-frame AO computed once per frame/screenshot from a depth prepass (normals are
    // reconstructed from depth - no G-buffer), denoised spatially, then multiplied onto
    // every render of the main scene. Background depth == 1 is discarded by the shaders,
    // so the grid and the backdrop stay untouched.
    const aoTargets = { depth: null, raw: null, denoised: null };
    let aoTexture = null;
    let aoVolTexture = null;

    const gtao = createGTAOMaterial(generateMagicSquareNoise());
    const pd = createPoissonDenoiseMaterial(generateDeterministicNoise(64));
    const overlay = createOverlayMaterial();
    const gtaoQuad = new THREE.QuadMesh(gtao.material);
    const pdQuad = new THREE.QuadMesh(pd.material);
    const overlayQuad = new THREE.QuadMesh(overlay.material);

    if (typeof window !== 'undefined') {
        // diagnostic handles for headless probes: the stages of the AO pass and its knobs
        window.__k3dAO = aoTargets;
        window.__k3dAOUniforms = gtao.uniforms;
    }

    function ensureAoTargets(width, height) {
        if (aoTargets.depth !== null
            && aoTargets.depth.width === width
            && aoTargets.depth.height === height) {
            return;
        }

        Object.keys(aoTargets).forEach((key) => {
            if (aoTargets[key] !== null) {
                aoTargets[key].dispose();
            }
        });

        // g carries the volumetric-shell marker (2.0) and the glow (3 + glow)
        aoTargets.depth = new THREE.RenderTarget(width, height, {
            minFilter: THREE.NearestFilter,
            magFilter: THREE.NearestFilter,
            format: THREE.RGFormat,
            type: THREE.FloatType,
        });
        aoTargets.raw = new THREE.RenderTarget(width, height, {
            minFilter: THREE.NearestFilter,
            magFilter: THREE.NearestFilter,
            type: THREE.HalfFloatType,
            depthBuffer: false,
        });
        aoTargets.denoised = new THREE.RenderTarget(width, height, {
            minFilter: THREE.LinearFilter,
            magFilter: THREE.LinearFilter,
            type: THREE.HalfFloatType,
            depthBuffer: false,
        });
        // occluder-class separation: volume-shell pixels take AO computed from the
        // shells alone, so meshes do not cast onto the whole ray integral
        aoTargets.depthVol = new THREE.RenderTarget(width, height, {
            minFilter: THREE.NearestFilter,
            magFilter: THREE.NearestFilter,
            format: THREE.RGFormat,
            type: THREE.FloatType,
        });
        aoTargets.denoisedVol = new THREE.RenderTarget(width, height, {
            minFilter: THREE.LinearFilter,
            magFilter: THREE.LinearFilter,
            type: THREE.HalfFloatType,
            depthBuffer: false,
        });
    }

    // the clear colour is renderer state others read later (the path tracer bakes it into its
    // backdrop), so it goes back to what it was
    const previousClear = new THREE.Color();

    // the clear rides in the pass that draws: on WebGPU a clear() is an encoder, a pass and a
    // submit of its own
    function renderCleared(target, depth, draw) {
        const previousAlpha = self.renderer.getClearAlpha();

        self.renderer.getClearColor(previousClear);
        self.renderer.setRenderTarget(target);
        self.renderer.setClearColor(0xffffff, 1);
        self.renderer.autoClear = true;
        self.renderer.autoClearDepth = depth;
        self.renderer.autoClearStencil = false;

        try {
            draw();
        } finally {
            self.renderer.autoClear = false;
            self.renderer.autoClearDepth = true;
            self.renderer.autoClearStencil = true;
            self.renderer.setClearColor(previousClear, previousAlpha);
        }
    }

    function runGTAO(depthTexture, width, height, diagonal, output) {
        const u = gtao.uniforms;

        u.tDepth.value = depthTexture;
        u.resolution.value.set(width, height);
        u.cameraProjectionMatrix.value.copy(self.camera.projectionMatrix);
        u.cameraProjectionMatrixInverse.value.copy(self.camera.projectionMatrixInverse);
        u.cameraFar.value = self.camera.far;
        // view-space units follow the data: aoRadius is a fraction of the scene
        // diagonal, aoStrength the shadow-deepening exponent (plot traits).
        // thickness stays coupled at 2x radius - undercutting the radius makes the
        // horizon test drop samples, which silently disables occlusion in wide cavities
        u.radius.value = K3D.parameters.aoRadius * diagonal;
        u.thickness.value = 2.0 * K3D.parameters.aoRadius * diagonal;
        u.scale.value = K3D.parameters.aoStrength;

        renderCleared(aoTargets.raw, false, () => gtaoQuad.render(self.renderer));

        pd.uniforms.tDiffuse.value = aoTargets.raw.texture;
        pd.uniforms.tDepth.value = depthTexture;
        pd.uniforms.resolution.value.set(width, height);
        pd.uniforms.cameraProjectionMatrixInverse.value.copy(self.camera.projectionMatrixInverse);
        pd.uniforms.cameraFar.value = self.camera.far;
        pd.uniforms.depthPhi.value = 0.02 * diagonal;

        renderCleared(output, false, () => pdQuad.render(self.renderer));
    }

    // Full-frame AO for the current camera. Must run before any chunked/strip rendering:
    // the overlay then samples this single buffer, so strips cannot seam.
    function computeAO(width, height) {
        aoTexture = null;

        if (K3D.parameters.renderer !== 'advanced'
            || K3D.parameters.cameraMode === cameraModes.volumeSides) {
            return;
        }

        // GTAO applies pow(ao, aoStrength), so at 0 the buffer is 1 everywhere
        if (K3D.parameters.aoStrength === 0) {
            return;
        }

        const world = K3D.getWorld();
        const box = new THREE.Box3().setFromObject(world.K3DObjects);

        if (box.isEmpty()) {
            return;
        }

        const diagonal = box.getSize(new THREE.Vector3()).length() || 1.0;

        ensureAoTargets(width, height);

        // depth prepass: only real geometry occludes. Lines have no surface for the
        // override material, volumes are back-side boxes that would occlude everything
        // behind them. Impostor spheres carry their own depth material and render in a
        // second, depth-tested pass - the override would rasterise their quads.
        const hidden = self.scene.children.filter((obj) => obj.isTransformControlsRoot && obj.visible);
        const impostors = [];
        const wireframes = [];
        const occluders = [];

        // the gizmos draw over everything and shade nothing
        hidden.forEach((obj) => {
            obj.visible = false;
        });

        world.K3DObjects.traverse((obj) => {
            if (!obj.visible) {
                return;
            }
            // a mesh's own depth material does not lift it over the opacity rule below; glass occludes nothing
            if (obj.isMesh && obj.material && !isCustomShader(obj.material)
                && ((obj.userData.k3dAODepthMaterial && obj.material.opacity < 0.5)
                    || obj.material.transmission > 0)) {
                obj.visible = false;
                hidden.push(obj);
                return;
            }
            if (obj.userData.k3dAODepthMaterial) {
                obj.visible = false;
                impostors.push(obj);
                return;
            }
            // the override material honours neither `wireframe` nor opacity: wireframes get a
            // second pass that keeps the flag, transparent surfaces are dropped
            if (obj.material && obj.material.wireframe && !isCustomShader(obj.material)) {
                obj.visible = false;
                wireframes.push(obj);
                return;
            }
            if (obj.isPoints || obj.isLine || obj.isSprite
                || (obj.material && (isCustomShader(obj.material)
                    // opacity >= 0.5 still reads as solid, so it keeps occluding
                    || obj.material.opacity < 0.5))) {
                obj.visible = false;
                hidden.push(obj);

                return;
            }
            if (obj.isMesh) {
                occluders.push(obj);
            }
        });

        // Nothing left that can cast occlusion: the whole chain would multiply the frame by 1
        if (occluders.length === 0 && impostors.length === 0 && wireframes.length === 0) {
            hidden.forEach((obj) => {
                obj.visible = true;
            });

            return;
        }

        self.camera.updateMatrixWorld();
        aoTargets.depth.viewport.set(0, 0, width, height);
        self.scene.overrideMaterial = depthMaterial;
        renderCleared(aoTargets.depth, true, () => self.renderer.render(self.scene, self.camera));
        self.scene.overrideMaterial = null;

        if (impostors.length > 0) {
            const meshesShown = [];

            world.K3DObjects.traverse((obj) => {
                if (obj.visible && obj.material) {
                    obj.visible = false;
                    meshesShown.push(obj);
                }
            });

            impostors.forEach((obj) => {
                obj.visible = true;
                obj.userData.k3dAOColorMaterial = obj.material;
                obj.material = obj.userData.k3dAODepthMaterial;
            });

            // no clear: depth-tested against the surfaces of the first pass
            self.renderer.render(self.scene, self.camera);

            impostors.forEach((obj) => {
                obj.material = obj.userData.k3dAOColorMaterial;
            });
            meshesShown.forEach((obj) => {
                obj.visible = true;
            });
        }

        if (wireframes.length > 0) {
            const meshesShown = [];

            world.K3DObjects.traverse((obj) => {
                if (obj.visible && obj.material) {
                    obj.visible = false;
                    meshesShown.push(obj);
                }
            });

            wireframes.forEach((obj) => {
                obj.visible = true;
            });

            // wireframe override, no clear: the wires depth-test against the first pass
            self.scene.overrideMaterial = depthMaterialWireframe;
            self.renderer.render(self.scene, self.camera);
            self.scene.overrideMaterial = null;

            wireframes.forEach((obj) => {
                obj.visible = false;
            });
            meshesShown.forEach((obj) => {
                obj.visible = true;
            });
        }

        hidden.concat(impostors, wireframes).forEach((obj) => {
            obj.visible = true;
        });

        runGTAO(aoTargets.depth.texture, width, height, diagonal, aoTargets.denoised);

        aoTexture = aoTargets.denoised.texture;
        aoVolTexture = aoTexture;

        const volumeShells = impostors.filter((obj) => obj.userData.k3dVolumeShell);

        if (volumeShells.length > 0) {
            const shown = [];

            world.K3DObjects.traverse((obj) => {
                if (obj.visible && obj.material) {
                    obj.visible = false;
                    shown.push(obj);
                }
            });
            volumeShells.forEach((obj) => {
                obj.visible = true;
                obj.userData.k3dAOColorMaterial = obj.material;
                obj.material = obj.userData.k3dAODepthMaterial;
            });

            renderCleared(aoTargets.depthVol, true, () => self.renderer.render(self.scene, self.camera));

            volumeShells.forEach((obj) => {
                obj.material = obj.userData.k3dAOColorMaterial;
                obj.visible = false;
            });
            shown.forEach((obj) => {
                obj.visible = true;
            });

            runGTAO(aoTargets.depthVol.texture, width, height, diagonal, aoTargets.denoisedVol);

            aoVolTexture = aoTargets.denoisedVol.texture;
        }

        self.renderer.setRenderTarget(null);
    }

    // the AO buffers the peel composition multiplies each layer by, or null without AO
    function aoState() {
        return aoTexture === null ? null : {
            texture: aoTexture,
            volTexture: aoVolTexture,
            depthTexture: aoTargets.depth.texture,
        };
    }

    // Multiplies the AO buffer onto whatever the main scene was just rendered into.
    // rt is the explicit target (screenshots); undefined is the frame target, which is
    // global and counted in drawing-buffer pixels like the canvas it replaces
    function applyAOOverlay(camera, rt, destination) {
        // only the advanced renderer computes this buffer; cinematic rasterises its preview
        // through the same path and would otherwise keep multiplying the last advanced frame in
        if (aoTexture === null || K3D.parameters.renderer !== 'advanced') {
            return;
        }

        const scale = overlay.uniforms.uvScale.value;
        const bias = overlay.uniforms.uvBias.value;

        overlay.uniforms.tAO.value = aoTexture;
        overlay.uniforms.tAOVol.value = aoVolTexture;
        overlay.uniforms.tDepth.value = aoTargets.depth.texture;

        if (rt && camera.view && camera.view.enabled) {
            // strip target: the fragment coordinate is target-local, the frustum covers
            // camera.view rows of the full frame (stretched over the whole target)
            const v = camera.view;

            scale.set(
                v.width / (rt.width * v.fullWidth),
                v.height / (rt.height * v.fullHeight),
            );
            bias.set(v.offsetX / v.fullWidth, (v.fullHeight - v.offsetY - v.height) / v.fullHeight);
        } else {
            scale.set(1 / destination.width, 1 / destination.height);
            bias.set(0, 0);
        }

        overlayQuad.render(self.renderer);
    }

    return {
        compute: computeAO,
        applyOverlay: applyAOOverlay,
        state: aoState,
    };
};

module.exports.createAODepthMaterial = createAODepthMaterial;
module.exports.isCustomShader = isCustomShader;
