const THREE = require('three');
const interactionsHelper = require('../helpers/Interactions');
const { typedArrayToThree } = require('../helpers/Fn');
const { areAllChangesResolve } = require('../helpers/Fn');
const { commonUpdate } = require('../helpers/Fn');
const { getSide } = require('../helpers/Fn');
const { guardIndices } = require('../helpers/Fn');
const {
    scaleToRange, colormapAt, filterableScalarData, uniform,
} = require('../helpers/nodes');
const {
    hasData, isChanged, createColormap, updateColormap, replaceTextureData, refreshBounds,
} = require('../helpers/liveFields');

const { TSL } = THREE;

/**
 * Loader strategy to handle Mesh object
 * @method Mesh
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @return {Object} 3D object ready to render
 */
module.exports = {
    create(config, K3D) {
        config.color = typeof (config.color) !== 'undefined' ? config.color : 255;
        config.opacity = typeof (config.opacity) !== 'undefined' ? config.opacity : 1.0;

        const modelMatrix = new THREE.Matrix4();
        const colorRange = config.color_range;
        const vertices = (config.vertices && config.vertices.data) || null;
        const indices = guardIndices((config.indices && config.indices.data) || null, vertices, 'mesh');
        const hasOpacityFunction = hasData(config.opacity_function);
        const geometry = new THREE.BufferGeometry();

        const colormap = createColormap(config);

        geometry.setAttribute('position', new THREE.BufferAttribute(vertices, 3));
        geometry.setIndex(new THREE.BufferAttribute(indices, 1));

        const texture = new THREE.Data3DTexture(
            filterableScalarData(config.volume.data),
            config.volume.shape[2],
            config.volume.shape[1],
            config.volume.shape[0],
        );
        texture.format = THREE.RedFormat;
        texture.type = typedArrayToThree(texture.image.data.constructor);

        texture.generateMipmaps = false;
        texture.minFilter = THREE.LinearFilter;
        texture.magFilter = THREE.LinearFilter;
        texture.wrapT = THREE.ClampToEdgeWrapping;
        texture.wrapS = THREE.ClampToEdgeWrapping;
        texture.needsUpdate = true;

        const uniforms = {
            opacity: uniform(config.opacity),
            low: uniform(colorRange[0]),
            high: uniform(colorRange[1]),
            volumeTexture: TSL.texture3D(texture),
            colormap: TSL.texture(colormap),
            b1: uniform(new THREE.Vector3(
                config.volume_bounds.data[0],
                config.volume_bounds.data[2],
                config.volume_bounds.data[4],
            )),
            b2: uniform(new THREE.Vector3(
                config.volume_bounds.data[1],
                config.volume_bounds.data[3],
                config.volume_bounds.data[5],
            )),
        };
        const material = new THREE.MeshBasicNodeMaterial({ side: getSide(config) });
        // the volume is placed by its bounds in world space, not by the mesh
        const coord = TSL.positionWorld.sub(uniforms.b1).div(uniforms.b2.sub(uniforms.b1));
        const value = scaleToRange(uniforms.volumeTexture.sample(coord).x, uniforms.low, uniforms.high);
        const scaled = TSL.max(TSL.min(value, 0.99), 0.01);

        material.uniforms = uniforms;
        material.colorNode = colormapAt(uniforms.colormap, scaled);
        material.opacityNode = uniforms.opacity;
        material.userData.k3dCustomShader = true;

        if (K3D.parameters.depthPeels === 0) {
            material.depthWrite = (config.opacity === 1.0 && !hasOpacityFunction);
            material.transparent = (config.opacity !== 1.0 || hasOpacityFunction);
        } else {
            K3D.peelMaterial(material);
        }

        if (config.flat_shading === false) {
            geometry.computeVertexNormals();
        }

        refreshBounds(geometry);

        const object = new THREE.Mesh(geometry, material);

        interactionsHelper.init(config, object, K3D);

        modelMatrix.set.apply(modelMatrix, config.model_matrix.data);
        object.applyMatrix4(modelMatrix);

        object.updateMatrixWorld();

        object.onRemove = function () {
            const materialUniforms = object.material.uniforms;

            if (materialUniforms.volumeTexture && materialUniforms.volumeTexture.value) {
                materialUniforms.volumeTexture.value.dispose();
                materialUniforms.volumeTexture.value = undefined;
            }

            if (materialUniforms.colormap && materialUniforms.colormap.value) {
                materialUniforms.colormap.value.dispose();
                materialUniforms.colormap.value = undefined;
            }
        };

        return Promise.resolve(object);
    },

    update(config, changes, obj, K3D) {
        const resolvedChanges = {};

        interactionsHelper.update(config, changes, resolvedChanges, obj);

        // texture coordinates come from the b1/b2 uniforms, nothing else derives
        // from vertices - a same-count morph is a plain position update
        if (typeof (changes.vertices) !== 'undefined' && !changes.vertices.timeSeries
            && typeof (changes.indices) === 'undefined'
            && obj.geometry.attributes.position.array.length === changes.vertices.data.length) {
            obj.geometry.attributes.position.array.set(changes.vertices.data);
            obj.geometry.attributes.position.needsUpdate = true;

            if (obj.geometry.attributes.normal) {
                obj.geometry.computeVertexNormals();
            }

            refreshBounds(obj.geometry);

            resolvedChanges.vertices = null;
        }

        if (isChanged(changes, 'volume')
            && replaceTextureData(obj.material.uniforms.volumeTexture.value, changes.volume)) {
            resolvedChanges.volume = null;
        }

        if (typeof (changes.color_range) !== 'undefined' && !changes.color_range.timeSeries) {
            obj.material.uniforms.low.value = changes.color_range[0];
            obj.material.uniforms.high.value = changes.color_range[1];

            resolvedChanges.color_range = null;
        }

        updateColormap(config, changes, resolvedChanges, obj.material.uniforms.colormap.value);

        commonUpdate(config, changes, resolvedChanges, obj, K3D);

        if (areAllChangesResolve(changes, resolvedChanges)) {
            return Promise.resolve({ json: config, obj });
        }
        return false;
    },
};
