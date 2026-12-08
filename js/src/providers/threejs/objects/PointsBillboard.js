const THREE = require('three');
const colorMapHelper = require('../../../core/lib/helpers/colorMap');
const interactionsHelper = require('../helpers/Interactions');
const pointsCallback = require('../interactions/PointsCallback');
const pointsIntersect = require('../interactions/PointsIntersect');
const Fn = require('../helpers/Fn');
const {
    scaleToRange, colormapAt, depthFromViewZ, windowDepth, uniform,
} = require('../helpers/nodes');
const {
    brdfLambert, brdfGGX, envIrradianceAt, MAX_DIR_LIGHTS,
} = require('../helpers/lightingNodes');

const { TSL } = THREE;
const { commonUpdate } = Fn;
const { areAllChangesResolve } = Fn;
const { getColorsArray } = Fn;

// The billboard of one point: a quad per instance, expanded in clip space to the pixel size
// gl_PointSize had - WebGPU draws point primitives one pixel wide. corner runs -1..1.
function createQuadGeometry(positions, colors, opacities, sizes, attribute) {
    const geometry = new THREE.InstancedBufferGeometry();
    const count = positions.length / 3;

    geometry.setAttribute('corner', new THREE.BufferAttribute(new Float32Array([-1, -1, 1, -1, 1, 1, -1, 1]), 2));
    geometry.setIndex([0, 1, 2, 0, 2, 3]);
    geometry.setAttribute('position', new THREE.InstancedBufferAttribute(new Float32Array(positions), 3));

    if (colors && colors.length > 0) {
        geometry.setAttribute('color', new THREE.InstancedBufferAttribute(colors, 3));
    }

    if (opacities && opacities.length > 0) {
        geometry.setAttribute('opacities', new THREE.InstancedBufferAttribute(opacities, 1)
            .setUsage(THREE.DynamicDrawUsage));
    }

    if (sizes && sizes.length > 0) {
        geometry.setAttribute('sizes', new THREE.InstancedBufferAttribute(sizes, 1)
            .setUsage(THREE.DynamicDrawUsage));
    }

    if (attribute && attribute.length > 0) {
        geometry.setAttribute('attributes', new THREE.InstancedBufferAttribute(attribute, 1)
            .setUsage(THREE.DynamicDrawUsage));
    }

    geometry.instanceCount = count;
    geometry.computeBoundingSphere();
    geometry.computeBoundingBox();

    return geometry;
}

/**
 * The impostor nodes one shader needs: the billboard vertex, the sphere surface under this
 * fragment and its colour. dot is a flat square sized in pixels; flat and 3d are spheres sized
 * in world units through the projection, exactly as their gl_PointSize was.
 */
function createImpostor(K3D, shader, opts) {
    const world = K3D.getWorld();
    const sizeNode = uniform(opts.pointSize);
    const tint = uniform(opts.tint);
    // three's points uniforms as WebGLRenderer refreshed them: size x pixel ratio, and half the
    // canvas height in CSS pixels whatever the target
    const size = sizeNode.mul(TSL.screenDPR);
    const scale = uniform(1.0).onRenderUpdate(() => world.height * 0.5);
    const corner = TSL.attribute('corner', 'vec2');
    const perPointSize = opts.sizes ? TSL.attribute('sizes', 'float') : null;
    const vColor = TSL.varyingProperty('vec4', 'vK3dPointColor');
    const vMv = TSL.varyingProperty('vec4', 'vK3dPointMv');

    const vertexNode = TSL.Fn(() => {
        const mv = TSL.modelViewMatrix.mul(TSL.vec4(TSL.positionGeometry, 1.0)).toVar();
        const projection = TSL.cameraProjectionMatrix;
        let pointSize;

        if (shader === 'dot') {
            pointSize = (perPointSize || size).mul(2.0);
        } else {
            const p11 = projection.element(1).y;
            const fov = TSL.atan(TSL.float(1.0).div(p11)).mul((2.0 * 180.0) / Math.PI);
            const fovCorrection = TSL.tan(fov.mul(Math.PI / 180.0 / 2.0));

            pointSize = (perPointSize || size).mul(scale.div(mv.z.negate())).div(fovCorrection);
        }

        const perPointOpacity = opts.opacities ? TSL.attribute('opacities', 'float') : TSL.float(1.0);

        if (opts.colorMap) {
            const scaled = scaleToRange(TSL.attribute('attributes', 'float'), opts.colorMap.low, opts.colorMap.high);
            const texel = colormapAt(opts.colorMap.colormap, scaled);

            vColor.assign(TSL.vec4(texel.rgb.mul(tint), texel.a.mul(perPointOpacity)));
        } else {
            vColor.assign(TSL.vec4(TSL.attribute('color', 'vec3'), perPointOpacity));
        }

        vMv.assign(mv);

        const clip = projection.mul(mv).toVar();

        // gl_PointSize pixels of the current target, a corner at 1 being half of them
        clip.xy.addAssign(corner.mul(pointSize).div(TSL.viewportSize).mul(clip.w));

        return clip;
    })();

    // gl_PointCoord's y ran downwards
    const impostor = TSL.vec2(corner.x, corner.y.negate());
    const distanceFromCenter = TSL.length(impostor);
    const normalizedDepth = TSL.sqrt(TSL.float(1.0).sub(distanceFromCenter.mul(distanceFromCenter)));
    // the sphere this fragment belongs to: with per-point sizes the uniform is the wrong radius
    const depthOfFragment = normalizedDepth.mul(perPointSize || size).mul(0.5);
    const surfaceViewZ = shader === 'dot' ? vMv.z : vMv.z.add(depthOfFragment);

    return {
        sizeNode,
        tint,
        vertexNode,
        vColor,
        vMv,
        impostor,
        normalizedDepth,
        depthOfFragment,
        surfaceViewZ,
        inside: distanceFromCenter.lessThanEqual(1.0),
    };
}

// the 3d shader's lighting: the light kit and the environment's SH digest, GGX on the key light
function litSphere(K3D, imp, roughness, metalness) {
    const lights = K3D.getWorld().k3dLightNodes;

    return TSL.Fn(() => {
        const normal = TSL.vec3(imp.impostor, imp.normalizedDepth).toVar();
        const viewDir = TSL.normalize(TSL.vec3(imp.vMv.xy, imp.vMv.z.add(imp.depthOfFragment)).negate()).toVar();
        // normal * mat3(viewMatrix): view to world
        const worldNormal = TSL.normalize(TSL.transpose(TSL.mat3(TSL.cameraViewMatrix)).mul(normal)).toVar();
        const color = imp.vColor;
        const diffuseColor = color.rgb.mul(TSL.float(1.0).sub(metalness)).toVar();
        // a var: an expression shared by branches is built inside the first one only
        const rough = TSL.max(roughness, 0.0525).toVar();
        const specularColor = TSL.mix(TSL.vec3(0.04), color.rgb, metalness).toVar();
        const irradiance = lights.ambient.add(envIrradianceAt(lights, worldNormal).mul(lights.envSurfaceBoost));
        const lambert = brdfLambert(diffuseColor).toVar();
        const diffuse = irradiance.mul(lambert).toVar();
        const specular = TSL.vec3(0.0).toVar();

        // only the key light gets a specular lobe, as in the GLSL
        TSL.If(lights.dirCount.greaterThan(0), () => {
            const lightDir = lights.dirDirections.element(0);
            const lightIrradiance = lights.dirColors.element(0)
                .mul(TSL.clamp(TSL.dot(lightDir, normal), 0.0, 1.0)).toVar();

            diffuse.addAssign(lightIrradiance.mul(lambert));
            specular.addAssign(lightIrradiance.mul(brdfGGX(lightDir, viewDir, normal, specularColor, 1.0, rough)));
        });

        // unrolled: statements after a TSL Loop with a uniform bound were lost from the shader
        for (let i = 1; i < MAX_DIR_LIGHTS; i++) {
            TSL.If(lights.dirCount.greaterThan(i), () => {
                const lightDir = lights.dirDirections.element(i);
                const lightIrradiance = lights.dirColors.element(i).mul(TSL.clamp(TSL.dot(lightDir, normal), 0.0, 1.0));

                diffuse.addAssign(lightIrradiance.mul(lambert));
            });
        }

        // advanced: the dominant directional light distilled from the environment's L1 band;
        // skipped in simple, where the GLSL compiled it out
        TSL.If(lights.envOn.equal(1), () => {
            const envDir = TSL.normalize(TSL.cameraViewMatrix.mul(TSL.vec4(lights.envLightDir, 0.0)).xyz).toVar();
            const envIrradiance = lights.envLightColor.mul(lights.envSurfaceBoost)
                .mul(TSL.clamp(TSL.dot(envDir, normal), 0.0, 1.0)).toVar();

            diffuse.addAssign(envIrradiance.mul(lambert));
            specular.addAssign(envIrradiance.mul(brdfGGX(envDir, viewDir, normal, specularColor, 1.0, rough)));
        });

        return diffuse.add(specular);
    })();
}

/**
 * Loader strategy to handle Points object
 * @method Points
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @return {Object} 3D object ready to render
 */
module.exports = {
    create(config, K3D) {
        const modelMatrix = new THREE.Matrix4();
        const color = new THREE.Color(config.color);
        const pointPositions = config.positions.data;
        const pointColors = (config.colors && config.colors.data) || null;
        const requested = (config.shader || 'flat').toLowerCase();
        // an unknown name drew as flat; the AO prepass still took any 3d* as a sphere
        const shader = ['dot', 'flat', '3d'].indexOf(requested) !== -1 ? requested : 'flat';
        let colors = null;
        const opacities = (config.opacities && config.opacities.data
            && config.opacities.data.length === pointPositions.length / 3) ? config.opacities.data : null;
        const sizes = (config.point_sizes && config.point_sizes.data
            && config.point_sizes.data.length === pointPositions.length / 3) ? config.point_sizes.data : null;
        const colorMap = (config.color_map && config.color_map.data) || null;
        let opacityFunction = (config.opacity_function && config.opacity_function.data) || null;
        const colorRange = config.color_range;
        const attribute = (config.attribute && config.attribute.data) || null;
        let colorMapNodes = null;

        if (attribute && colorRange && colorMap && attribute.length > 0
            && colorRange.length > 0 && colorMap.length > 0) {
            if (opacityFunction === null || opacityFunction.length === 0) {
                opacityFunction = [colorMap[0], 1.0, colorMap[colorMap.length - 4], 1.0];

                config.opacity_function = {
                    data: opacityFunction,
                    shape: [4],
                };
            }

            const canvas = colorMapHelper.createCanvasGradient(colorMap, 1024, 1, opacityFunction);
            const colormap = new THREE.CanvasTexture(
                canvas,
                THREE.UVMapping,
                THREE.ClampToEdgeWrapping,
                THREE.ClampToEdgeWrapping,
                THREE.NearestFilter,
                THREE.NearestFilter,
            );
            colormap.needsUpdate = true;

            colorMapNodes = {
                low: uniform(colorRange[0]),
                high: uniform(colorRange[1]),
                colormap: TSL.texture(colormap),
            };
        } else {
            colors = (pointColors && pointColors.length === pointPositions.length / 3
                ? Fn.tintedColors(pointColors, color) : getColorsArray(color, pointPositions.length / 3)
            );
        }

        const imp = createImpostor(K3D, shader, {
            pointSize: config.point_size,
            // multiplies the colormap; the colours carry it already
            tint: colorMapNodes ? color.clone() : new THREE.Color(1, 1, 1),
            sizes,
            opacities,
            colorMap: colorMapNodes,
        });
        const roughness = uniform(typeof (config.roughness) !== 'undefined' ? config.roughness : 0.4);
        const metalness = uniform(typeof (config.metalness) !== 'undefined' ? config.metalness : 0.0);
        const material = new THREE.MeshBasicNodeMaterial({ opacity: config.opacity });

        material.vertexNode = imp.vertexNode;

        if (shader !== 'dot') {
            material.maskNode = imp.inside;
            material.depthNode = depthFromViewZ(imp.surfaceViewZ);
        }

        material.colorNode = shader === '3d'
            ? TSL.vec4(litSphere(K3D, imp, roughness, metalness), 1.0)
            : TSL.vec4(imp.vColor.rgb, 1.0);
        material.opacityNode = imp.vColor.a.mul(TSL.materialOpacity);
        material.userData.k3dCustomShader = true;
        material.uniforms = {
            roughness,
            metalness,
            k3dTint: imp.tint,
            ...(colorMapNodes || {}),
        };

        // what update() and the picking read: the point size of the material
        Object.defineProperty(material, 'size', {
            get: () => imp.sizeNode.value,
            set: (v) => {
                imp.sizeNode.value = v;
            },
        });

        if (K3D.parameters.depthPeels !== 0) {
            material.blending = THREE.NoBlending;
            K3D.peelMaterial(material, windowDepth(imp.surfaceViewZ));
        } else {
            material.depthWrite = (config.opacity === 1.0 && opacities === null);
            material.transparent = (config.opacity !== 1.0 || opacities !== null);
        }

        const object = new THREE.Mesh(
            createQuadGeometry(pointPositions, colors, opacities, sizes, colorMapNodes ? attribute : null),
            material,
        );

        if (requested.indexOf('3d') === 0) {
            // analytic sphere depth for the AO prepass - the override material there
            // would rasterise the billboard quads
            const depthMaterial = new THREE.MeshBasicNodeMaterial();

            depthMaterial.vertexNode = imp.vertexNode;
            depthMaterial.maskNode = imp.inside;
            depthMaterial.depthNode = depthFromViewZ(imp.surfaceViewZ);
            depthMaterial.outputNode = TSL.vec4(imp.surfaceViewZ, 0.0, 0.0, 1.0);
            depthMaterial.userData.k3dCustomShader = true;
            depthMaterial.blending = THREE.NoBlending;

            object.userData.k3dAODepthMaterial = depthMaterial;
        }

        if (shader !== 'dot') {
            Fn.expandBoundingBox(object.geometry.boundingBox, config.point_size * 0.5);
        }

        object.userData.pointSizeInPixels = (shader === 'dot');

        interactionsHelper.init(
            config,
            object,
            K3D,
            pointsCallback,
            pointsIntersect.prepareGeometry(object.geometry),
            pointsIntersect.Intersect,
        );

        modelMatrix.set.apply(modelMatrix, config.model_matrix.data);
        object.applyMatrix4(modelMatrix);

        object.updateMatrixWorld();

        return Promise.resolve(object);
    },
    update(config, changes, obj, K3D) {
        const resolvedChanges = {};

        if (typeof (changes.positions) !== 'undefined' && !changes.positions.timeSeries
            && changes.positions.data.length === obj.geometry.attributes.position.array.length) {
            obj.geometry.attributes.position.array.set(changes.positions.data);
            obj.geometry.attributes.position.needsUpdate = true;

            obj.geometry.computeBoundingSphere();
            obj.geometry.computeBoundingBox();

            resolvedChanges.positions = null;

            if (obj.interactions) {
                obj.stopInteraction();

                interactionsHelper.init(
                    config,
                    obj,
                    K3D,
                    pointsCallback,
                    pointsIntersect.prepareGeometry(obj.geometry),
                    pointsIntersect.Intersect,
                );
            }
        }

        if (typeof (changes.color_range) !== 'undefined' && !changes.color_range.timeSeries
            && obj.geometry.attributes.attributes) {
            obj.material.uniforms.low.value = changes.color_range[0];
            obj.material.uniforms.high.value = changes.color_range[1];

            resolvedChanges.color_range = null;
        }

        if (((typeof (changes.color_map) !== 'undefined' && !changes.color_map.timeSeries)
                || (typeof (changes.opacity_function) !== 'undefined' && !changes.opacity_function.timeSeries))
            && obj.geometry.attributes.attributes) {
            const canvas = colorMapHelper.createCanvasGradient(
                (changes.color_map && changes.color_map.data) || config.color_map.data,
                1024,
                1,
                (changes.opacity_function && changes.opacity_function.data) || config.opacity_function.data,
            );

            obj.material.uniforms.colormap.value.image = canvas;
            obj.material.uniforms.colormap.value.needsUpdate = true;

            resolvedChanges.color_map = null;
            resolvedChanges.opacity_function = null;
        }

        if (typeof (changes.attribute) !== 'undefined' && !changes.attribute.timeSeries
            && obj.geometry.attributes.attributes
            && changes.attribute.data.length === obj.geometry.attributes.attributes.array.length) {
            obj.geometry.attributes.attributes.array.set(changes.attribute.data);
            obj.geometry.attributes.attributes.needsUpdate = true;

            resolvedChanges.attribute = null;
        }

        if (typeof (changes.point_size) !== 'undefined' && !changes.point_size.timeSeries) {
            // the AO depth material shares the impostor's size node
            obj.material.size = changes.point_size;

            if (config.shader !== 'dot') {
                obj.geometry.computeBoundingBox();
                Fn.expandBoundingBox(obj.geometry.boundingBox, changes.point_size * 0.5);
            }

            resolvedChanges.point_size = null;
        }

        if (typeof (changes.point_sizes) !== 'undefined' && !changes.point_sizes.timeSeries
            && obj.geometry.attributes.sizes
            && changes.point_sizes.data.length === obj.geometry.attributes.sizes.array.length) {
            obj.geometry.attributes.sizes.array.set(changes.point_sizes.data);
            obj.geometry.attributes.sizes.needsUpdate = true;

            resolvedChanges.point_sizes = null;
        }

        if (typeof (changes.opacities) !== 'undefined' && !changes.opacities.timeSeries
            && obj.geometry.attributes.opacities
            && changes.opacities.data.length === obj.geometry.attributes.opacities.array.length) {
            obj.geometry.attributes.opacities.array.set(changes.opacities.data);
            obj.geometry.attributes.opacities.needsUpdate = true;

            resolvedChanges.opacities = null;
        }

        if (typeof (changes.color) !== 'undefined' && !changes.color.timeSeries) {
            const pointColors = config.colors && config.colors.data && config.colors.data.length > 0
                ? config.colors.data : null;

            // the base colour multiplies the colours and the colormap
            if (obj.geometry.attributes.color) {
                obj.geometry.attributes.color.array.set(pointColors !== null
                    ? Fn.tintedColors(pointColors, new THREE.Color(changes.color))
                    : getColorsArray(
                        new THREE.Color(changes.color),
                        obj.geometry.attributes.color.array.length / 3,
                    ));
                obj.geometry.attributes.color.needsUpdate = true;
            } else if (obj.material.uniforms.k3dTint) {
                obj.material.uniforms.k3dTint.value.set(changes.color);
            }

            resolvedChanges.color = null;
        }

        if (typeof (changes.colors) !== 'undefined' && !changes.colors.timeSeries
            && obj.geometry.attributes.color
            && changes.colors.data.length === obj.geometry.attributes.color.array.length / 3) {
            obj.geometry.attributes.color.array.set(
                Fn.tintedColors(changes.colors.data, new THREE.Color(config.color)),
            );
            obj.geometry.attributes.color.needsUpdate = true;

            resolvedChanges.colors = null;
        }

        interactionsHelper.update(config, changes, resolvedChanges, obj);

        commonUpdate(config, changes, resolvedChanges, obj, K3D);

        if (areAllChangesResolve(changes, resolvedChanges)) {
            return Promise.resolve({ json: config, obj });
        }
        return false;
    },
};
