const THREE = require('three');
const BufferGeometryUtils = require('three/examples/jsm/utils/BufferGeometryUtils');
const { areAllChangesResolve } = require('../helpers/Fn');
const { applyModelMatrix, commonUpdate } = require('../helpers/Fn');
const { refreshBounds } = require('../helpers/liveFields');

/**
 * Loader strategy to handle STL object
 * @method STL
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @return {Object} 3D object ready to render
 */
module.exports = {
    create(config, K3D) {
        config.visible = typeof (config.visible) !== 'undefined' ? config.visible : true;
        config.color = typeof (config.color) !== 'undefined' ? config.color : 255;
        config.wireframe = typeof (config.wireframe) !== 'undefined' ? config.wireframe : false;
        config.flat_shading = typeof (config.flat_shading) !== 'undefined' ? config.flat_shading : true;
        config.roughness = typeof (config.roughness) !== 'undefined' ? config.roughness : 0.4;
        config.metalness = typeof (config.metalness) !== 'undefined' ? config.metalness : 0.0;

        const loader = new THREE.STLLoader();
        const MaterialConstructor = config.wireframe ? THREE.MeshBasicMaterial : THREE.MeshStandardMaterial;
        // MeshBasicMaterial warns about every lighting parameter, so the wireframe branch gets none
        let material = new MaterialConstructor(config.wireframe ? {
            color: config.color,
            side: THREE.DoubleSide,
            wireframe: true,
        } : {
            color: config.color,
            emissive: 0,
            roughness: config.roughness,
            metalness: config.metalness,
            flatShading: config.flat_shading,
            side: THREE.DoubleSide,
            wireframe: false,
        });
        const { text } = config;
        const { binary } = config;
        let geometry;

        if (text === null || typeof (text) === 'undefined') {
            geometry = loader.parse(binary.data.buffer);
        } else {
            geometry = loader.parse(text);
        }

        if (geometry.hasColors) {
            material = new THREE.MeshStandardMaterial({
                opacity: geometry.alpha,
                // the alpha comes from the file's COLOR= header and did nothing without this;
                // side matches the branch above, which is what stops an open model from
                // showing through its own back faces
                transparent: geometry.alpha < 1.0,
                depthWrite: geometry.alpha >= 1.0,
                side: THREE.DoubleSide,
                roughness: config.roughness,
                metalness: config.metalness,
                vertexColors: true,
                flatShading: config.flat_shading,
                wireframe: config.wireframe,
            });
        }

        if (K3D.parameters.depthPeels !== 0) {
            material.blending = THREE.NoBlending;
            K3D.peelMaterial(material);
            material.userData.k3dPeelDepthOut = true;
        }

        if (config.flat_shading === false) {
            // the normals of the file are its facets', and would keep every corner apart
            geometry.deleteAttribute('normal');
            geometry = BufferGeometryUtils.mergeVertices(geometry);
            geometry.computeVertexNormals();
        }

        const object = new THREE.Mesh(geometry, material);

        refreshBounds(geometry);

        applyModelMatrix(object, config.model_matrix);

        return Promise.resolve(object);
    },

    update(config, changes, obj, K3D) {
        const resolvedChanges = {};

        if (typeof (changes.color) !== 'undefined' && !changes.color.timeSeries
            && obj.material && obj.material.color) {
            // the colours of the file stand on their own, as in create()
            if (!obj.material.vertexColors) {
                obj.material.color.set(changes.color);
            }

            resolvedChanges.color = null;
        }

        commonUpdate(config, changes, resolvedChanges, obj, K3D);

        if (areAllChangesResolve(changes, resolvedChanges)) {
            return Promise.resolve({ json: config, obj });
        }
        return false;
    },
};
