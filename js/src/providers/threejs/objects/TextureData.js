const THREE = require('three');
const interactionsHelper = require('../helpers/Interactions');
const { areAllChangesResolve } = require('../helpers/Fn');
const { commonUpdate } = require('../helpers/Fn');
const { typedArrayToThree } = require('../helpers/Fn');
const {
    scaleToRange, colormapAt, filterableScalarData, uniform,
} = require('../helpers/nodes');
const { isNaNValue } = require('../helpers/volumeNodes');
const {
    hasData, isChanged, createColormap, updateColormap, replaceTextureData,
} = require('../helpers/liveFields');

const { TSL } = THREE;

/**
 * Loader strategy to handle Texture object
 * @method Line
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @return {Object} 3D object ready to render
 */
module.exports = {
    create(config, K3D) {
        return new Promise((resolve) => {
            const geometry = new THREE.PlaneGeometry(1, 1);
            const modelMatrix = new THREE.Matrix4();
            const hasOpacityFunction = hasData(config.opacity_function);
            const colorRange = config.color_range;

            config.interpolation = typeof (config.interpolation) !== 'undefined' ? config.interpolation : true;

            const texture = new THREE.DataTexture(
                filterableScalarData(config.attribute.data),
                config.attribute.shape[1],
                config.attribute.shape[0],
                THREE.RedFormat,
                typedArrayToThree(filterableScalarData(config.attribute.data).constructor),
            );

            if (config.interpolation) {
                texture.minFilter = THREE.LinearFilter;
                texture.magFilter = THREE.LinearFilter;
                texture.anisotropy = K3D.getWorld().renderer.getMaxAnisotropy();
            } else {
                texture.minFilter = THREE.NearestFilter;
                texture.magFilter = THREE.NearestFilter;
                texture.anisotropy = 0;
            }

            texture.generateMipmaps = false;

            texture.needsUpdate = true;

            const colormap = createColormap(config);

            const uniforms = {
                low: uniform(colorRange[0]),
                high: uniform(colorRange[1]),
                map: TSL.texture(texture),
                colormap: TSL.texture(colormap),
            };

            const material = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide });

            // one pass even when transparent, as the ShaderMaterial of 3.2 drew it
            material.forceSinglePass = true;

            material.uniforms = uniforms;
            material.colorNode = TSL.Fn(() => {
                const value = uniforms.map.sample(TSL.uv()).x.toVar();
                const color = colormapAt(uniforms.colormap, scaleToRange(value, uniforms.low, uniforms.high));

                // a NaN is no data: transparent, so the alpha test drops it
                return TSL.select(isNaNValue(value), TSL.vec4(0.0), color);
            })();
            // the shader discarded at color.a <= 0.01, which is what alphaTest does here
            material.alphaTest = 0.01;
            material.userData.k3dCustomShader = true;

            if (K3D.parameters.depthPeels === 0) {
                // Texture has no opacity trait, so this is undefined and every texture was
                // drawn in the transparent pass with depth writes off
                const opacity = typeof (config.opacity) !== 'undefined' ? config.opacity : 1.0;

                material.depthWrite = (opacity === 1.0 && !hasOpacityFunction);
                material.transparent = (opacity !== 1.0 || hasOpacityFunction);
            } else {
                material.blending = THREE.NoBlending;
                K3D.peelMaterial(material);
                material.userData.k3dPeelDepthOut = true;
            }

            if (config.puv.data.length === 9) {
                const positionArray = geometry.attributes.position.array;

                const p = new THREE.Vector3().fromArray(config.puv.data, 0);
                const u = new THREE.Vector3().fromArray(config.puv.data, 3);
                const v = new THREE.Vector3().fromArray(config.puv.data, 6);

                p.toArray(positionArray, 0);
                p.clone().add(u).toArray(positionArray, 3);
                p.clone().add(v).toArray(positionArray, 6);
                p.clone().add(v).add(u).toArray(positionArray, 9);

                geometry.computeVertexNormals();
            }

            geometry.computeBoundingSphere();
            geometry.computeBoundingBox();

            const object = new THREE.Mesh(geometry, material);

            interactionsHelper.init(config, object, K3D);

            modelMatrix.set.apply(modelMatrix, config.model_matrix.data);
            object.applyMatrix4(modelMatrix);
            object.updateMatrixWorld();

            object.onRemove = function () {
                object.material.uniforms.map.value.dispose();
                object.material.uniforms.map.value = undefined;
                object.material.uniforms.colormap.value.dispose();
                object.material.uniforms.colormap.value = undefined;
            };

            resolve(object);
        });
    },

    update(config, changes, obj, K3D) {
        const resolvedChanges = {};

        interactionsHelper.update(config, changes, resolvedChanges, obj);

        if (typeof (changes.color_range) !== 'undefined' && !changes.color_range.timeSeries) {
            obj.material.uniforms.low.value = changes.color_range[0];
            obj.material.uniforms.high.value = changes.color_range[1];

            resolvedChanges.color_range = null;
        }

        updateColormap(config, changes, resolvedChanges, obj.material.uniforms.colormap.value);

        if (isChanged(changes, 'attribute')
            && replaceTextureData(obj.material.uniforms.map.value, changes.attribute)) {
            resolvedChanges.attribute = null;
        }

        commonUpdate(config, changes, resolvedChanges, obj, K3D);

        if (areAllChangesResolve(changes, resolvedChanges)) {
            return Promise.resolve({ json: config, obj });
        }
        return false;
    },
};
