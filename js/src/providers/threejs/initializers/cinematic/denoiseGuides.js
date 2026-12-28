const THREE = require('three');
const { readTarget } = require('../../helpers/gpu');
const { placeholder } = require('../passes/blit');
const quadMaterial = require('./quadMaterial');

const { uniform, texture, screenUV } = THREE.TSL;

/**
 * What Open Image Denoise is guided by: albedo and normals of the first surface, rasterised
 * from the scene the tracer was given and averaged over the lens.
 * @param {Object} K3D current K3D instance
 * @param {Object} self the world the Renderer initializer runs on
 */
module.exports = function createDenoiseGuides(K3D, self) {
    // the scene the tracer was handed: the auxiliary buffers have to see the same geometry
    let lastProxyScene = null;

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

    return {
        setScene(proxyScene) {
            lastProxyScene = proxyScene;
        },
        render: renderAuxBuffers,
        // whether the next render has a first surface to describe: it decides the network
        hasSurface() {
            return !hasMedium();
        },
    };
};
