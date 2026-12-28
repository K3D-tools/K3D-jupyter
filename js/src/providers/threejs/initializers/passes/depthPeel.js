const THREE = require('three');
const { toTex } = require('./aoNodes');
const { k3dToneMap, placeholder } = require('./blit');
const { createVolumePeelNodes } = require('../../helpers/volumeNodes');
const { forgetBlendState } = require('../../helpers/gpu');

const {
    Fn, If, Discard, vec2, vec4, int, uniform, texture, mrt, output, mix, max, clamp,
    screenUV, viewportUV, positionView, cameraNear, cameraFar, viewZToPerspectiveDepth, renderGroup,
} = THREE.TSL;

const farTexture = new THREE.DataTexture(new Float32Array([1, 1, 1, 1]), 1, 1, THREE.RGBAFormat, THREE.FloatType);

farTexture.needsUpdate = true;

/**
 * The nodes every peeled material shares: the layer, the previous layer's depth and the mask that
 * discards what is not strictly behind it. Depth is window depth, as WebGL's gl_FragCoord.z was.
 */
function createPeelNodes() {
    // shared: in the object group a new layer would rewrite the uniform buffer of every object drawn
    const layer = uniform(0, 'int').setGroup(renderGroup);
    const prevDepth = texture(farTexture);
    // bridges the ulp disagreement between the depth written and the depth tested
    const depthOffset = uniform(0.0000001).setGroup(renderGroup);
    const fragmentDepth = viewZToPerspectiveDepth(positionView.z, cameraNear, cameraFar);

    // a material that computes its own depth (impostors) builds the mask from that
    const maskFor = (depth) => layer.equal(int(0)).or(
        prevDepth.sample(screenUV).r.add(depthOffset).sub(depth).lessThan(0.0),
    );

    return {
        layer,
        prevDepth,
        depthOffset,
        fragmentDepth,
        maskFor,
        mask: maskFor(fragmentDepth),
        depthOutputFor: (depth) => vec4(depth, 0.0, 0.0, 1.0),
    };
}

/**
 * Depth peeling: the scene in layers front to back, composited into one accumulator, with volumes
 * marched in the segments between the layers (#277). Orthogonal to the renderer mode. Every layer
 * is one MRT pass: attachment 0 the layer colour, attachment 1 its depth (peelDepth).
 * @param {Object} K3D current K3D instance
 * @param {Object} self the world the Renderer initializer runs on
 * @param {Object} shared resources of the raster pipeline; aoState() is null without AO
 */
module.exports = function createDepthPeel(K3D, self, shared) {
    const { toneMappingMode, aoState } = shared;
    const peel = createPeelNodes();
    const targets = [];
    const mrtTargets = [];
    const layerMRT = mrt({
        output,
        peelDepth: peel.depthOutputFor(peel.fragmentDepth),
    });

    // empty layer, far plane
    layerMRT.setClearColor('output', 0x000000, 0);
    layerMRT.setClearColor('peelDepth', 0xff0000, 1);

    self.k3dPeel = peel;
    // the segment bounds every volume marches between, shared with the cinematic volume layer
    self.k3dVolumePeel = createVolumePeelNodes();

    // a material taking part in the peel; impostors pass the depth they compute themselves
    K3D.peelMaterial = function (material, depth) {
        const mask = depth ? peel.maskFor(depth) : peel.mask;

        // a material may discard on its own (the slice outline), the peel only adds to that
        material.maskNode = material.maskNode ? material.maskNode.and(mask) : mask;

        if (depth) {
            material.mrtNode = mrt({ peelDepth: peel.depthOutputFor(depth) });
        }

        // a layer lands on an empty target and is composited premultiplied: blending would
        // multiply its colour by alpha twice. One marked opaque is not blended either: with
        // these flags three takes the alpha of its texture for 1
        material.blending = material.userData.k3dOpaque ? THREE.NormalBlending : THREE.NoBlending;
        // translucent or not: only the depth test keeps the nearest fragment of a layer
        material.depthWrite = true;
        material.userData.k3dPeelDepthOut = true;
    };

    // --- composition ---
    const u = {
        source: texture(placeholder),
        tAO: texture(placeholder),
        tAOVol: texture(placeholder),
        tAODepth: texture(placeholder),
        aoScale: uniform(new THREE.Vector2(1, 1)),
        aoBias: uniform(new THREE.Vector2(0, 0)),
        aoEnabled: uniform(0, 'int'),
        mode: uniform(1, 'int'),
    };

    // three merges texture nodes that hold one texture when the shader is built (the placeholder,
    // or tAOVol === tAO without a volume) into a single binding, for good
    [u.source, u.tAO, u.tAOVol, u.tAODepth].forEach((node) => {
        node.mergeable = false;
    });

    const compositeNode = Fn(() => {
        const src = u.source.sample(viewportUV).toVar();
        const result = vec4(src).toVar();
        // vUv as the GLSL had it: viewport-relative, bottom-up
        const aoUv = toTex(u.aoBias.add(vec2(viewportUV.x, viewportUV.y.oneMinus()).mul(u.aoScale))).toVar();

        If(u.mode.equal(int(0)), () => {
            // the accumulator is premultiplied - the curve expects straight colour
            If(toneMappingMode.notEqual(int(0)).and(result.a.greaterThan(0.0)), () => {
                result.assign(vec4(k3dToneMap(result.rgb.div(result.a), toneMappingMode).mul(result.a), result.a));
            });
        }).ElseIf(u.mode.equal(int(2)), () => {
            // volume segments arrive premultiplied by the ray march; self-occlusion of the
            // medium, floored - deep AO of a corrugated isosurface would drop to black noise
            If(u.aoEnabled.equal(int(1)), () => {
                result.assign(vec4(result.rgb.mul(max(u.tAOVol.sample(aoUv).r, 0.4)), result.a));
            });
        }).Else(() => {
            result.assign(vec4(result.rgb.mul(result.a), result.a));

            If(u.aoEnabled.equal(int(1)), () => {
                // geometry layers take the mesh-and-shell AO, glowing surfaces only in part
                const ao = u.tAO.sample(aoUv).r.toVar();
                const glow = u.tAODepth.sample(aoUv).g;

                If(glow.greaterThan(2.5), () => {
                    ao.assign(mix(ao, 1.0, clamp(glow.sub(3.0), 0.0, 1.0)));
                });

                result.assign(vec4(result.rgb.mul(ao), result.a));
            });
        });

        If(result.a.equal(0.0), () => {
            Discard();
        });

        return result;
    })();

    function compositeMaterial(blendSrc, blendDst) {
        const material = new THREE.NodeMaterial();

        material.fragmentNode = compositeNode;
        material.transparent = true;
        material.depthTest = false;
        material.depthWrite = false;
        material.premultipliedAlpha = false;
        material.blending = THREE.CustomBlending;
        material.blendEquation = THREE.AddEquation;
        material.blendEquationAlpha = THREE.AddEquation;
        material.blendSrc = blendSrc;
        material.blendDst = blendDst;
        material.blendSrcAlpha = blendSrc;
        material.blendDstAlpha = blendDst;

        return material;
    }

    // layers go under what is accumulated; the finished accumulator goes over the destination
    const underQuad = new THREE.QuadMesh(compositeMaterial(THREE.OneMinusDstAlphaFactor, THREE.OneFactor));
    const overQuad = new THREE.QuadMesh(compositeMaterial(THREE.OneFactor, THREE.OneMinusSrcAlphaFactor));

    // [0], [1] - unused slots kept for the segment bounds; [2] - accumulator; [3] - segment colour.
    // Half-float accumulation rounds to 8 bits once, at the final blit.
    function ensureTargets(rawWidth, rawHeight) {
        const width = Math.max(1, Math.round(rawWidth));
        const height = Math.max(1, Math.round(rawHeight));

        if (targets.length > 0
            && targets[2].width === width
            && targets[2].height === height) {
            return;
        }

        while (targets.length) {
            const t = targets.pop();

            if (t) {
                t.dispose();
            }
        }

        targets.push(null, null);

        targets.push(new THREE.RenderTarget(width, height, {
            minFilter: THREE.NearestFilter,
            magFilter: THREE.NearestFilter,
            type: THREE.HalfFloatType,
            depthBuffer: false,
        }));

        targets.push(new THREE.RenderTarget(width, height, {
            minFilter: THREE.NearestFilter,
            magFilter: THREE.NearestFilter,
            type: THREE.HalfFloatType,
        }));

        while (mrtTargets.length) {
            mrtTargets.pop().dispose();
        }

        // flip/flop: attachment 0 layer colour, attachment 1 the depth the next peel tests against
        for (let i = 0; i < 2; i++) {
            const target = new THREE.RenderTarget(width, height, {
                count: 2,
                minFilter: THREE.NearestFilter,
                magFilter: THREE.NearestFilter,
                type: THREE.HalfFloatType,
            });

            target.textures[0].name = 'output';
            target.textures[1].name = 'peelDepth';
            target.textures[1].format = THREE.RedFormat;
            target.textures[1].type = THREE.FloatType;

            mrtTargets.push(target);
        }
    }

    const peelViewport = new THREE.Vector4();

    function depthPeelRender(scene, camera, rt) {
        if (self.refreshUserLights) {
            self.refreshUserLights(camera);
        }

        const destination = rt || self.frameTarget();

        if (typeof (rt) === 'undefined' || rt === null) {
            rt = undefined;
            // peels cover exactly the region the composite lands in; with renderingSteps > 1 that
            // is one strip, and a full-frame target would hold it stretched and get point-sampled
            peelViewport.copy(destination.viewport);
            ensureTargets(peelViewport.z, peelViewport.w);
        } else {
            ensureTargets(rt.width, rt.height);
        }

        // restore exactly what was hidden - a filter-based restore would resurrect
        // objects the user hid while their opacity was 0
        const opacityHidden = [];

        K3D.getWorld().K3DObjects.children.forEach((obj) => {
            if (obj.visible && obj.material && obj.material.opacity <= 0.0) {
                obj.visible = false;
                opacityHidden.push(obj);
            }
        });

        // anything built without the mask (outlines, helpers of an object) would be drawn whole
        // into every layer
        K3D.getWorld().K3DObjects.traverse((obj) => {
            const { material } = obj;

            if (obj.visible && material && !Array.isArray(material) && !obj.userData.k3dVolumeSegments
                && !(material.userData && material.userData.k3dPeelDepthOut)) {
                K3D.peelMaterial(material);
                material.needsUpdate = true;
            }
        });

        peel.layer.value = 0;
        peel.prevDepth.value = farTexture;

        // AO multiplies each layer and segment during composition, not the final
        // blit - the finished image mixes volume light with the geometry behind it
        const ao = aoState();

        u.aoEnabled.value = ao !== null ? 1 : 0;

        if (ao !== null) {
            u.tAO.value = ao.texture;
            u.tAOVol.value = ao.volTexture;
            u.tAODepth.value = ao.depthTexture;

            if (camera.view && camera.view.enabled) {
                // strip target: vUv covers camera.view rows of the full-frame AO buffer
                const v = camera.view;

                u.aoScale.value.set(v.width / v.fullWidth, v.height / v.fullHeight);
                u.aoBias.value.set(
                    v.offsetX / v.fullWidth,
                    (v.fullHeight - v.offsetY - v.height) / v.fullHeight,
                );
            } else {
                u.aoScale.value.set(1, 1);
                u.aoBias.value.set(0, 0);
            }
        }

        const accumulator = targets[2];
        const { autoClear } = self.renderer;

        self.renderer.setRenderTarget(accumulator);
        self.renderer.setClearColor(0, 0);
        self.renderer.clear();

        const layers = K3D.parameters.depthPeels;

        function renderLayer(index) {
            const target = mrtTargets[index % 2];

            self.renderer.setRenderTarget(target);
            self.renderer.setMRT(layerMRT);
            self.renderer.autoClear = true;
            self.renderer.render(scene, camera);
            self.renderer.autoClear = autoClear;
            self.renderer.setMRT(null);
            forgetBlendState(self.renderer);
        }

        function layerDepthTexture(index) {
            return mrtTargets[index % 2].textures[1];
        }

        function compositeTexture(source, mode) {
            u.source.value = source;
            u.mode.value = mode;
            self.renderer.setRenderTarget(accumulator);
            underQuad.render(self.renderer);
        }

        // volumes leave the geometry passes: their box neither peels nor occludes,
        // and the march runs as per-segment passes interleaved between the layers (#277)
        const volumeObjects = [];

        K3D.getWorld().K3DObjects.traverse((obj) => {
            if (obj.visible && obj.userData.k3dVolumeSegments) {
                volumeObjects.push(obj);
                obj.visible = false;
            }
        });

        function renderVolumeSegments(nearTexture, farDepthTexture) {
            if (volumeObjects.length === 0 || !self.k3dVolumePeel) {
                return;
            }

            const volumePeel = self.k3dVolumePeel;
            const shown = [];

            volumePeel.segment.value = 1;
            volumePeel.nearTexture.value = nearTexture;
            volumePeel.farTexture.value = farDepthTexture;
            volumePeel.invProjection.value.copy(camera.projectionMatrixInverse);
            volumePeel.invView.value.copy(camera.matrixWorld);

            // leaves only - hiding the K3DObjects group itself would hide the volumes too
            K3D.getWorld().K3DObjects.traverse((obj) => {
                if (obj.visible && obj.material) {
                    obj.visible = false;
                    shown.push(obj);
                }
            });
            volumeObjects.forEach((obj) => {
                obj.visible = true;
            });

            self.renderer.setRenderTarget(targets[3]);
            self.renderer.setClearColor(0, 0);
            self.renderer.clear(true, true, false);
            self.renderer.render(scene, camera);

            volumeObjects.forEach((obj) => {
                obj.visible = false;
            });
            shown.forEach((obj) => {
                obj.visible = true;
            });

            // the march output is already premultiplied - composite it as-is
            compositeTexture(targets[3].texture, 2);

            volumePeel.segment.value = 0;
        }

        camera.updateMatrixWorld();

        // layer 0: the mask discards nothing
        renderLayer(0);
        renderVolumeSegments(null, layerDepthTexture(0));
        compositeTexture(mrtTargets[0].textures[0], 1);

        for (let i = 0; i < layers; i++) {
            peel.prevDepth.value = layerDepthTexture(i);
            peel.layer.value = i + 1;

            renderLayer(i + 1);
            renderVolumeSegments(layerDepthTexture(i), layerDepthTexture(i + 1));
            compositeTexture(mrtTargets[(i + 1) % 2].textures[0], 1);
        }

        peel.layer.value = 0;
        peel.prevDepth.value = farTexture;
        renderVolumeSegments(layerDepthTexture(layers), null);

        volumeObjects.forEach((obj) => {
            obj.visible = true;
        });

        // final blit of the accumulator
        self.renderer.setRenderTarget(destination);
        u.source.value = accumulator.texture;
        u.mode.value = 0;
        overQuad.render(self.renderer);

        opacityHidden.forEach((obj) => {
            obj.visible = true;
        });
    }

    return {
        render: depthPeelRender,
        nodes: peel,
    };
};

module.exports.createPeelNodes = createPeelNodes;
