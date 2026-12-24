const THREE = require('three');
const _ = require('../../../lodash');
const { volumeChannels } = require('../helpers/Fn');
const { isChunked, createVolumeFields } = require('../helpers/volumeField');
const { volumeShape } = require('../../../core/lib/helpers/chunkedField');
const { areAllChangesResolve } = require('../helpers/Fn');
const { commonUpdate } = require('../helpers/Fn');
const { ensure256size } = require('../helpers/Fn');
const { depthFromViewZ } = require('../helpers/nodes');
const {
    isChanged, createColormap, updateColormap, replaceTextureData,
} = require('../helpers/liveFields');
const {
    createClipPlanes, createVolumeUniforms, uniformsContract, createMIPMarch, marchMaterial, aoShellFragment,
} = require('../helpers/volumeNodes');

// the colour of an RGB volume is its own, the ramp carries only the alpha
const rampOptions = (config) => ({ ramp: true, rgb: volumeChannels(volumeShape(config)) > 1 });

/**
 * Loader strategy to handle Volume object
 * @method Volume
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @param {K3D}
 * @return {Object} 3D object ready to render
 */
module.exports = {
    create(config, K3D) {
        config.samples = config.samples || 512.0;
        config.gradient_step = config.gradient_step || 0.005;
        config.interpolation = typeof (config.interpolation) !== 'undefined' ? config.interpolation : true;

        const randomMul = typeof (window.randomMul) !== 'undefined' ? window.randomMul : 255.0;
        const geometry = new THREE.BoxGeometry(1, 1, 1);
        const modelMatrix = new THREE.Matrix4();
        const translation = new THREE.Vector3();
        const rotation = new THREE.Quaternion();
        const scale = new THREE.Vector3();
        let mask = null;
        let maskEnabled = false;
        const colorRange = config.color_range;
        const isRgbVolume = rampOptions(config).rgb;
        const { samples } = config;
        let jitterTexture;

        modelMatrix.set.apply(modelMatrix, config.model_matrix.data);
        modelMatrix.decompose(translation, rotation, scale);

        // a NaN of a chunked volume is no data: it must never be the maximum
        const [field] = createVolumeFields(config, { linear: config.interpolation, hole: 'lowest' }, K3D);
        const texture = field.texture;

        jitterTexture = new THREE.DataTexture(
            new Uint8Array(_.range(64 * 64).map(() => randomMul * Math.random())),
            64,
            64,
            THREE.RedFormat,
            THREE.UnsignedByteType,
        );
        jitterTexture.minFilter = THREE.LinearFilter;
        jitterTexture.magFilter = THREE.LinearFilter;
        jitterTexture.wrapS = THREE.MirroredRepeatWrapping;
        jitterTexture.wrapT = THREE.MirroredRepeatWrapping;
        jitterTexture.generateMipmaps = false;
        jitterTexture.needsUpdate = true;

        const colormap = createColormap(config, rampOptions(config));

        if (config.mask.data.length > 0 && config.mask_opacities.data.length > 0) {
            mask = new THREE.Data3DTexture(
                config.mask.data,
                config.mask.shape[2],
                config.mask.shape[1],
                config.mask.shape[0],
            );
            mask.format = THREE.RedFormat;
            mask.type = THREE.UnsignedByteType;

            mask.generateMipmaps = false;
            mask.minFilter = THREE.NearestFilter;
            mask.magFilter = THREE.NearestFilter;
            mask.wrapS = THREE.ClampToEdgeWrapping;
            mask.wrapT = THREE.ClampToEdgeWrapping;
            mask.needsUpdate = true;

            maskEnabled = true;
        }

        const u = createVolumeUniforms({
            translation,
            rotation,
            scale,
            low: typeof (colorRange[0]) === 'number' ? colorRange[0] : 0.0,
            high: typeof (colorRange[1]) === 'number' ? colorRange[1] : 1.0,
            samples,
            gradientStep: config.gradient_step,
            roughness: typeof (config.roughness) !== 'undefined' ? config.roughness : 0.25,
            metalness: typeof (config.metalness) !== 'undefined' ? config.metalness : 0.0,
            volumeTexture: texture,
            field: field.sparse ? field : null,
            colormap,
            jitterTexture,
            mask,
            maskOpacities: ensure256size(config.mask_opacities.data),
        });
        const opts = { rgb: isRgbVolume, mask: maskEnabled };

        geometry.computeBoundingSphere();
        geometry.computeBoundingBox();

        const object = new THREE.Mesh(geometry);
        const clip = createClipPlanes(K3D, object);
        const color = createMIPMarch(K3D, u, clip, opts);

        object.material = marchMaterial(color.march(), false);
        object.material.uniforms = uniformsContract(u);
        object.material.userData.k3dRgbVolume = isRgbVolume;
        object.applyMatrix4(modelMatrix);
        object.updateMatrixWorld();

        // with depth peeling the maximum is taken per segment between the layers, as a Volume
        // composites; drawn whole into every layer it was composited once per layer
        object.userData.k3dVolumeSegments = true;

        // the occluder shell for the AO prepass: the maximum-intensity point, when the
        // colormap alpha there crosses one half
        const shell = createMIPMarch(K3D, u, clip, { ...opts, aoPass: true });

        object.userData.k3dVolumeShell = true;
        object.userData.k3dAODepthMaterial = marchMaterial(
            aoShellFragment(shell.march, depthFromViewZ),
            true,
        );

        object.onRemove = function () {
            if (object.material.uniforms.volumeTexture.value) {
                object.material.uniforms.volumeTexture.value.dispose();
            }

            if (field.sparse) {
                field.indirection.dispose();
            }

            if (object.material.uniforms.mask && object.material.uniforms.mask.value) {
                object.material.uniforms.mask.value.dispose();
                object.material.uniforms.mask.value = undefined;
            }

            object.material.uniforms.colormap.value.dispose();
            jitterTexture.dispose();
            jitterTexture = undefined;
        };

        return Promise.resolve(object);
    },

    update(config, changes, obj, K3D) {
        const resolvedChanges = {};

        // the march reads the box off these uniforms, and only create() ever filled them
        if (typeof (changes.model_matrix) !== 'undefined' && !changes.model_matrix.timeSeries) {
            const matrix = new THREE.Matrix4();

            matrix.set.apply(matrix, changes.model_matrix.data);
            matrix.decompose(
                obj.material.uniforms.translation.value,
                obj.material.uniforms.rotation.value,
                obj.material.uniforms.scale.value,
            );
        }

        if (typeof (changes.color_range) !== 'undefined' && !changes.color_range.timeSeries) {
            obj.material.uniforms.low.value = changes.color_range[0];
            obj.material.uniforms.high.value = changes.color_range[1];

            resolvedChanges.color_range = null;
        }

        if (isChanged(changes, 'volume') && !isChunked(config)
            && replaceTextureData(obj.material.uniforms.volumeTexture.value, changes.volume)) {
            resolvedChanges.volume = null;
        }

        updateColormap(
            config,
            changes,
            resolvedChanges,
            obj.material.uniforms.colormap.value,
            { ramp: true, rgb: obj.material.userData.k3dRgbVolume },
        );

        if (isChanged(changes, 'mask') && obj.material.uniforms.mask.value !== null
            && replaceTextureData(obj.material.uniforms.mask.value, changes.mask)) {
            resolvedChanges.mask = null;
        }

        if (typeof (changes.mask_opacities) !== 'undefined' && !changes.mask_opacities.timeSeries) {
            // maskOpacities is always a 256-entry array; the mask texture is what says whether
            // the shader has USE_MASK at all, and without it the object has to be rebuilt
            if (obj.material.uniforms.mask.value !== null) {
                obj.material.uniforms.maskOpacities.value = ensure256size(changes.mask_opacities.data);

                resolvedChanges.mask_opacities = null;
            }
        }

        ['samples', 'gradient_step', 'roughness', 'metalness'].forEach((key) => {
            if (isChanged(changes, key)) {
                obj.material.uniforms[key].value = changes[key];
                resolvedChanges[key] = null;
            }
        });

        commonUpdate(config, changes, resolvedChanges, obj, K3D);

        if (areAllChangesResolve(changes, resolvedChanges)) {
            return Promise.resolve({ json: config, obj });
        }
        return false;
    },
};
