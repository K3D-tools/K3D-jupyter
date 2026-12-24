const THREE = require('three');
const { scaleToRange, colormapAt } = require('../helpers/nodes');
const Fn = require('../helpers/Fn');
const {
    readPoints, setColoring, colorMapUniforms, setBlending, setBounds, preparePicking, updatePoints,
} = require('../helpers/PointsData');

const { TSL } = THREE;

// a size is a diameter, and the geometry already has the one it was built with
function placeInstances(object, points) {
    const { positions, sizes, size } = points;
    const matrix = new THREE.Matrix4();

    for (let i = 0; i < points.count; i++) {
        const s = (sizes ? sizes[i] : size) / object.userData.builtPointSize;

        matrix.makeScale(s, s, s).setPosition(positions[i * 3], positions[i * 3 + 1], positions[i * 3 + 2]);
        object.setMatrixAt(i, matrix);
    }

    object.instanceMatrix.needsUpdate = true;
    // three computes these off the instance matrices once and caches them; left stale, frustum
    // culling tests the moved points against where they used to be and hides them outright
    object.boundingBox = null;
    object.boundingSphere = null;

    setBounds(object.geometry, points, size * 0.5);
}

/**
 * Loader strategy to handle Points object
 * @method PointsMesh
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configuration params from JSON
 * @return {Object} 3D object ready to render
 */
module.exports = {
    create(config, K3D) {
        config.roughness = typeof (config.roughness) !== 'undefined' ? config.roughness : 0.4;

        const points = readPoints(config);
        const meshDetail = typeof (config.mesh_detail) !== 'undefined' ? config.mesh_detail : 2;
        const builtPointSize = points.size || 1.0;
        const geometry = new THREE.IcosahedronGeometry(builtPointSize * 0.5, meshDetail);
        const uniforms = colorMapUniforms(points);

        setColoring(geometry, points);

        // A real MeshStandardMaterial - the colormap and per-point opacity are grafted onto
        // its chunks, so environment lighting and future three upgrades apply untouched.
        const material = new THREE.MeshStandardMaterial({
            roughness: config.roughness,
            metalness: config.metalness,
            opacity: config.opacity,
            vertexColors: uniforms === null,
        });

        // the colormap multiplies the base colour, the way colours do
        if (uniforms) {
            material.color = points.color.clone();
        }

        material.uniforms = uniforms || {};

        // the colormap and the per-point opacity, per instance, on top of three's own colour chain
        let pointColor = null;
        let pointOpacity = null;

        if (uniforms) {
            const texel = TSL.varying(colormapAt(
                uniforms.colormap,
                scaleToRange(TSL.attribute('attributes', 'float'), uniforms.low, uniforms.high),
            ));

            pointColor = texel.rgb;
            pointOpacity = texel.a;
        }

        if (points.opacities) {
            const perPoint = TSL.attribute('opacities', 'float');

            pointOpacity = pointOpacity ? pointOpacity.mul(perPoint) : perPoint;
        }

        if (pointColor) {
            material.colorNode = TSL.vec4(TSL.materialColor.rgb.mul(pointColor), 1.0);
        }

        if (pointOpacity) {
            material.opacityNode = TSL.materialOpacity.mul(pointOpacity);
        }

        if (K3D.parameters.depthPeels === 0) {
            setBlending(material, config.opacity, points);
        } else {
            K3D.peelMaterial(material);
            material.blending = THREE.NoBlending;
        }

        const object = new THREE.InstancedMesh(geometry, material, points.count);
        object.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
        // the picking scales it by the instance
        object.userData.builtPointSize = builtPointSize;
        object.k3dPoints = points;

        placeInstances(object, points);
        preparePicking(config, object, K3D);
        Fn.skipWhenEmpty(object);
        Fn.applyModelMatrix(object, config.model_matrix);

        return Promise.resolve(object);
    },

    update(config, changes, obj, K3D) {
        return updatePoints(config, changes, obj, K3D, placeInstances);
    },
};
