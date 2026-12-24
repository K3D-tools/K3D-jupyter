const THREE = require('three');
const Fn = require('../helpers/Fn');
const {
    readPoints, setInstanced, setColoring, colorMapUniforms, setBlending, setBounds, preparePicking, updatePoints,
} = require('../helpers/PointsData');
const {
    scaleToRange, colormapAt, depthFromViewZ, windowDepth, uniform,
} = require('../helpers/nodes');
const {
    brdfLambert, brdfGGX, envIrradianceAt, MAX_DIR_LIGHTS,
} = require('../helpers/lightingNodes');

const { TSL } = THREE;
// a mirrored model matrix turns the quads over; they are flat, so one pass draws them
const BOTH_SIDES = { side: THREE.DoubleSide, forceSinglePass: true };

// The billboard of one point: a quad per instance, expanded in clip space to the pixel size
// gl_PointSize had - WebGPU draws point primitives one pixel wide. corner runs -1..1.
function createQuadGeometry(points, shader) {
    const geometry = new THREE.InstancedBufferGeometry();

    geometry.setAttribute('corner', new THREE.BufferAttribute(new Float32Array([-1, -1, 1, -1, 1, 1, -1, 1]), 2));
    geometry.setIndex([0, 1, 2, 0, 2, 3]);
    geometry.instanceCount = points.count;

    setColoring(geometry, points);
    setShape(geometry, points, shader);

    return geometry;
}

function setShape(geometry, points, shader) {
    setInstanced(geometry, 'position', points.positions, 3);

    if (points.sizes) {
        setInstanced(geometry, 'sizes', points.sizes, 1);
    }

    // a dot is sized in pixels
    geometry.boundingSphere = setBounds(geometry, points, shader === 'dot' ? 0.0 : points.size * 0.5);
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
        const points = readPoints(config);
        const { shader } = config;
        const colorMapNodes = colorMapUniforms(points);

        const imp = createImpostor(K3D, shader, {
            pointSize: points.size,
            // multiplies the colormap; the colours carry it already
            tint: colorMapNodes ? points.color.clone() : new THREE.Color(1, 1, 1),
            sizes: points.sizes,
            opacities: points.opacities,
            colorMap: colorMapNodes,
        });
        const roughness = uniform(typeof (config.roughness) !== 'undefined' ? config.roughness : 0.4);
        const metalness = uniform(typeof (config.metalness) !== 'undefined' ? config.metalness : 0.0);
        const material = new THREE.MeshBasicNodeMaterial({ opacity: config.opacity, ...BOTH_SIDES });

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
            setBlending(material, config.opacity, points);
        }

        const object = new THREE.Mesh(createQuadGeometry(points, shader), material);

        if (shader === '3d') {
            // analytic sphere depth for the AO prepass - the override material there
            // would rasterise the billboard quads
            const depthMaterial = new THREE.MeshBasicNodeMaterial(BOTH_SIDES);

            depthMaterial.vertexNode = imp.vertexNode;
            depthMaterial.maskNode = imp.inside;
            depthMaterial.depthNode = depthFromViewZ(imp.surfaceViewZ);
            depthMaterial.outputNode = TSL.vec4(imp.surfaceViewZ, 0.0, 0.0, 1.0);
            depthMaterial.userData.k3dCustomShader = true;
            depthMaterial.blending = THREE.NoBlending;

            object.userData.k3dAODepthMaterial = depthMaterial;
        }

        object.userData.pointSizeInPixels = (shader === 'dot');

        object.k3dPoints = points;
        preparePicking(config, object, K3D);
        Fn.skipWhenEmpty(object);
        Fn.applyModelMatrix(object, config.model_matrix);

        return Promise.resolve(object);
    },
    update(config, changes, obj, K3D) {
        return updatePoints(config, changes, obj, K3D, (object, points) => {
            // the AO depth material shares the impostor's size node
            object.material.size = points.size;
            setShape(object.geometry, points, object.userData.pointSizeInPixels ? 'dot' : '3d');
        });
    },
};
