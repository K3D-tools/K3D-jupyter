const THREE = require('three');
const interactionsVolumeSlice = require('../interactions/VolumeSlice');
const interactionsHelper = require('../helpers/Interactions');
const { createCanvasColorList } = require('../../../core/lib/helpers/colorMap');
const volumeChannels = require('../helpers/Fn').volumeChannels;
const { isChunked, createVolumeFields } = require('../helpers/volumeField');
const { volumeShape } = require('../../../core/lib/helpers/chunkedField');
const areAllChangesResolve = require('../helpers/Fn').areAllChangesResolve;
const { applyModelMatrix, commonUpdate, currentValue } = require('../helpers/Fn');
const { isNaNValue } = require('../helpers/volumeNodes');
const {
    hasData, isChanged, createColormap, updateColormap, replaceTextureData, refreshBounds,
} = require('../helpers/liveFields');
const { scaleToRange, uniform } = require('../helpers/nodes');

const { TSL } = THREE;

const normals = [
    1.0, 0.0, 0.0,
    1.0, 0.0, 0.0,
    1.0, 0.0, 0.0,
    1.0, 0.0, 0.0,

    0.0, 1.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 1.0, 0.0,
    0.0, 1.0, 0.0,

    0.0, 0.0, 1.0,
    0.0, 0.0, 1.0,
    0.0, 0.0, 1.0,
    0.0, 0.0, 1.0,
];

function getTexture(data) {
    const activeMasks = createCanvasColorList(data);

    return new THREE.CanvasTexture(
        activeMasks,
        THREE.UVMapping,
        THREE.ClampToEdgeWrapping,
        THREE.ClampToEdgeWrapping,
        THREE.NearestFilter,
        THREE.NearestFilter,
    );
}

function getPositions(slice, shape) {
    const ret = new Float32Array(3 * 3 * 4).fill(0);
    const deltaX = (slice[0] + 0.5) / shape[2];
    const deltaY = (slice[1] + 0.5) / shape[1];
    const deltaZ = (slice[2] + 0.5) / shape[0];

    if (deltaX >= 0) {
        ret.set([
            -0.5 + deltaX, -0.5, -0.5,
            -0.5 + deltaX, 0.5, -0.5,
            -0.5 + deltaX, 0.5, 0.5,
            -0.5 + deltaX, -0.5, 0.5,
        ], 0);
    }

    if (deltaY >= 0) {
        ret.set([
            -0.5, -0.5 + deltaY, -0.5,
            0.5, -0.5 + deltaY, -0.5,
            0.5, -0.5 + deltaY, 0.5,
            -0.5, -0.5 + deltaY, 0.5,
        ], 3 * 4);
    }

    if (deltaZ >= 0) {
        ret.set([
            -0.5, -0.5, -0.5 + deltaZ,
            0.5, -0.5, -0.5 + deltaZ,
            0.5, 0.5, -0.5 + deltaZ,
            -0.5, 0.5, -0.5 + deltaZ,
        ], 2 * 3 * 4);
    }

    return ret;
}

// a 3D texture node must always hold a texture; an absent mask is this one
const emptyMask = new THREE.Data3DTexture(new Uint8Array(1), 1, 1, 1);

emptyMask.format = THREE.RedFormat;
emptyMask.needsUpdate = true;

const emptyStrip = new THREE.DataTexture(new Uint8Array(4), 1, 1);

emptyStrip.needsUpdate = true;

function replaceStrip(node, data) {
    if (node.value && node.value !== emptyStrip) {
        node.value.dispose();
    }

    node.value = getTexture(data);
    node.value.needsUpdate = true;
}

// a uniform whose value is a texture and may be replaced or cleared: the node keeps a placeholder
function textureUniform(node, placeholder) {
    return {
        get value() {
            return node.value === placeholder ? null : node.value;
        },
        set value(v) {
            node.value = v || placeholder;
        },
    };
}

function volumeCount(config) {
    return isChunked(config) || !Array.isArray(config.volume) ? 1 : config.volume.length;
}

/**
 * Up to two scalar volumes through a 1D or 2D colormap, or one RGB volume, with label masks.
 */
function createSliceMaterial(config, opts, K3D) {
    const d = {
        low: [], high: [], volumeTexture: [], volumeSize: [],
    };
    // dense volumes or the one its chunks describe: the shader below only samples them
    const fields = createVolumeFields(config, { linear: config.interpolation > 0 }, K3D);

    fields.forEach((field, id) => {
        d.volumeTexture.push(field.texture);
        // an RGB slice has no range to window
        d.low.push(typeof (config.color_range[id * 2]) === 'number' ? config.color_range[id * 2] : 0.0);
        d.high.push(typeof (config.color_range[id * 2 + 1]) === 'number' ? config.color_range[id * 2 + 1] : 1.0);
        d.volumeSize.push(field.size);
    });

    const lowNode = TSL.uniformArray(d.low, 'float');
    const highNode = TSL.uniformArray(d.high, 'float');
    const opacity = uniform(config.opacity);
    const maskOpacity = uniform(config.mask_opacity);
    const activeMasksCount = uniform(opts.activeMasksCount, 'int');
    const colormapNode = TSL.texture(opts.colormap);
    const maskNode = TSL.texture3D(opts.mask && opts.mask.isTexture ? opts.mask : emptyMask);
    const maskColorsNode = TSL.texture(opts.maskColors && opts.maskColors.isTexture ? opts.maskColors : emptyStrip);
    const activeMasksNode = TSL.texture(opts.activeMasks && opts.activeMasks.isTexture ? opts.activeMasks : emptyStrip);
    // getPositions already puts the plane at the centre of the voxel
    const coord = TSL.positionGeometry.add(0.5);
    const cubic = config.interpolation === 2;

    const sampleVolume = (i) => {
        const node = fields[i];

        if (!cubic) {
            return node.sample(coord);
        }

        const R = TSL.vec3(d.volumeSize[i].x, d.volumeSize[i].y, d.volumeSize[i].z);
        const U = coord.mul(R).add(0.5);
        const F = TSL.fract(U);
        const smooth = TSL.floor(U).add(F.mul(F).mul(TSL.float(3.0).sub(F.mul(2.0))));

        return node.sample(smooth.sub(0.5).div(R));
    };

    const material = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide });

    // one pass even when transparent, as the ShaderMaterial of 3.2 drew it
    material.forceSinglePass = true;

    material.colorNode = TSL.Fn(() => {
        const texelColor = TSL.vec4(0.0).toVar();

        if (opts.isRgbVolume) {
            // the colour is the measurement; a slice is opaque and its alpha is the object's opacity
            texelColor.assign(TSL.vec4(sampleVolume(0).rgb, 1.0));
        } else {
            const cm = [TSL.float(0.5), TSL.float(0.5)];

            d.volumeTexture.slice(0, 2).forEach((texture, i) => {
                const value = sampleVolume(i).x.toVar();

                // a NaN is no data: nothing is drawn there
                TSL.If(isNaNValue(value), () => {
                    TSL.Discard();
                });

                const scaled = scaleToRange(value, lowNode.element(i), highNode.element(i));

                cm[i] = TSL.max(TSL.min(scaled, 0.99), 0.01);
            });

            texelColor.assign(colormapNode.sample(TSL.vec2(cm[0], cm[1])));
        }

        TSL.If(activeMasksCount.greaterThan(0), () => {
            const maskValue = TSL.floor(maskNode.sample(coord).r.mul(255.0).add(0.5)).toVar();

            TSL.Loop({
                start: 0, end: activeMasksCount, type: 'int', condition: '<',
            }, ({ i }) => {
                const at = TSL.vec2(TSL.float(i).div(255.0), 0.5);
                const active = TSL.int(activeMasksNode.sample(at).b.mul(255.0).add(0.5));

                TSL.If(active.equal(TSL.int(maskValue)), () => {
                    const maskColor = maskColorsNode.sample(TSL.vec2(maskValue.div(255.0), 0.5)).rgb;

                    texelColor.assign(TSL.vec4(
                        TSL.mix(texelColor.rgb, texelColor.rgb.mul(maskColor), maskOpacity),
                        texelColor.a,
                    ));
                    TSL.Break();
                });
            });
        });

        return texelColor;
    })();
    material.opacityNode = opacity;
    material.userData.k3dCustomShader = true;
    material.userData.k3dRgbVolume = opts.isRgbVolume;

    // the contract update(), the picking and onRemove() read
    material.uniforms = {
        opacity,
        maskOpacity,
        activeMasksCount,
        low: { value: d.low },
        high: { value: d.high },
        volumeTexture: { value: d.volumeTexture },
        volumeSize: { value: d.volumeSize },
        fields,
        colormap: colormapNode,
        mask: textureUniform(maskNode, emptyMask),
        maskColors: textureUniform(maskColorsNode, emptyStrip),
        activeMasks: textureUniform(activeMasksNode, emptyStrip),
    };

    return material;
}

/**
 * Loader strategy to handle Volume Slice object
 * @method VolumeSlice
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @return {Object} 3D object ready to render
 */
module.exports = {
    create(config, K3D) {
        config.color = typeof (config.color) !== 'undefined' ? config.color : 255;
        config.mask_opacity = typeof (config.mask_opacity) !== 'undefined' ? config.mask_opacity : 0.5;
        config.opacity = typeof (config.opacity) !== 'undefined' ? config.opacity : 1.0;
        config.interpolation = typeof (config.interpolation) !== 'undefined' ? config.interpolation : 1;

        const geometry = new THREE.BufferGeometry();
        let mask = [];
        let maskColors = [];
        let activeMasks = [];
        let activeMasksCount = 0;
        const hasOpacityFunction = hasData(config.opacity_function);

        const shape = volumeShape(config);

        if (!isChunked(config)) {
            config.volume = Array.isArray(config.volume) ? config.volume : [config.volume];
        }

        const isRgbVolume = volumeChannels(shape) > 1;
        // the shader ignores it under USE_RGB_VOLUME, but the uniform has to hold a texture
        const colormap = createColormap(config, { rgb: isRgbVolume, dim: isRgbVolume ? 1 : volumeCount(config) });

        geometry.setAttribute(
            'position',
            new THREE.BufferAttribute(
                getPositions(
                    [config.slice_x, config.slice_y, config.slice_z],
                    shape,
                ),
                3,
            ),
        );
        geometry.setAttribute(
            'normals',
            new THREE.BufferAttribute(new Float32Array(normals), 3),
        );

        geometry.setIndex(new THREE.BufferAttribute(new Uint32Array([
            0, 1, 2, 0, 2, 3,
            4, 5, 6, 4, 6, 7,
            8, 9, 10, 8, 10, 11,
        ]), 1));

        if (config.mask.data.length > 0 && config.color_map_masks.data.length > 0) {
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

            activeMasks = getTexture(config.active_masks.data);
            maskColors = getTexture(config.color_map_masks.data);

            activeMasksCount = config.active_masks.data.length;
        }

        const material = createSliceMaterial(config, {
            colormap, mask, maskColors, activeMasks, activeMasksCount, isRgbVolume,
        }, K3D);

        material.depthWrite = (config.opacity === 1.0 && !hasOpacityFunction);
        material.transparent = (config.opacity !== 1.0 || hasOpacityFunction);

        if (K3D.parameters.depthPeels !== 0) {
            K3D.peelMaterial(material);
        }

        if (config.flat_shading === false) {
            geometry.computeVertexNormals();
        }

        refreshBounds(geometry);

        const object = new THREE.Mesh(geometry, material);

        applyModelMatrix(object, config.model_matrix);

        interactionsHelper.init(config, object, K3D, interactionsVolumeSlice);

        object.onRemove = function () {
            const materialUniforms = object.material.uniforms;

            // a field owns its textures, the indirection of a chunked one included
            materialUniforms.fields.forEach((field) => field.dispose());
            materialUniforms.volumeTexture.value = undefined;

            ['mask', 'colormap', 'activeMasks', 'maskColors'].forEach((name) => {
                const node = materialUniforms[name];

                if (!node || !node.value) {
                    return;
                }

                if (Array.isArray(node.value)) {
                    node.value.forEach((texture) => {
                        if (texture && texture.dispose) {
                            texture.dispose();
                        }
                    });
                } else if (node.value.dispose) {
                    node.value.dispose();
                }

                node.value = undefined;
            });
        };

        return Promise.resolve(object);
    },

    update(config, changes, obj, K3D) {
        const resolvedChanges = {};

        if (typeof (changes.color_range) !== 'undefined' && !changes.color_range.timeSeries) {
            if (Array.isArray(obj.material.uniforms.low.value)) {
                // one pair per channel, the same layout addTextureToUniforms built
                for (let id = 0; id < obj.material.uniforms.low.value.length; id += 1) {
                    if (typeof (changes.color_range[id * 2 + 1]) === 'number') {
                        obj.material.uniforms.low.value[id] = changes.color_range[id * 2];
                        obj.material.uniforms.high.value[id] = changes.color_range[id * 2 + 1];
                    }
                }
            } else {
                obj.material.uniforms.low.value = changes.color_range[0];
                obj.material.uniforms.high.value = changes.color_range[1];
            }

            resolvedChanges.color_range = null;
        }

        const sliceKeys = ['slice_x', 'slice_y', 'slice_z'];

        if (sliceKeys.some((key) => isChanged(changes, key))) {
            const size = obj.material.uniforms.volumeSize.value[0];
            const { position } = obj.geometry.attributes;

            position.array.set(getPositions(
                sliceKeys.map((key) => currentValue(config, changes, key)),
                [size.z, size.y, size.x],
            ));
            position.needsUpdate = true;
            refreshBounds(obj.geometry);

            sliceKeys.filter((key) => isChanged(changes, key)).forEach((key) => {
                resolvedChanges[key] = null;
            });
        }

        if (isChanged(changes, 'volume') && !isChunked(config)) {
            const volumes = Array.isArray(changes.volume) ? changes.volume : [changes.volume];
            const textures = obj.material.uniforms.volumeTexture.value;

            if (volumes.length === textures.length
                && volumes.every((volume, i) => replaceTextureData(textures[i], volume))) {
                resolvedChanges.volume = null;
            }
        }

        if (isChanged(changes, 'mask') && obj.material.uniforms.mask.value
            && replaceTextureData(obj.material.uniforms.mask.value, changes.mask)) {
            resolvedChanges.mask = null;
        }

        if (typeof (changes.active_masks) !== 'undefined' && !changes.active_masks.timeSeries) {
            replaceStrip(obj.material.uniforms.activeMasks, changes.active_masks.data);
            // without a mask texture there is no label to be active
            obj.material.uniforms.activeMasksCount.value = obj.material.uniforms.mask.value
                ? changes.active_masks.data.length : 0;

            resolvedChanges.active_masks = null;
        }

        // create() makes the mask only when there are colours for it: gaining or losing them rebuilds
        if (typeof (changes.color_map_masks) !== 'undefined' && !changes.color_map_masks.timeSeries
            && (changes.color_map_masks.data.length > 0) === (obj.material.uniforms.mask.value !== null)) {
            replaceStrip(obj.material.uniforms.maskColors, changes.color_map_masks.data);

            resolvedChanges.color_map_masks = null;
        }

        if (typeof (changes.mask_opacity) !== 'undefined' && !changes.mask_opacity.timeSeries) {
            obj.material.uniforms.maskOpacity.value = changes.mask_opacity;

            resolvedChanges.mask_opacity = null;
        }

        updateColormap(config, changes, resolvedChanges, obj.material.uniforms.colormap.value, {
            rgb: obj.material.userData.k3dRgbVolume,
            dim: obj.material.userData.k3dRgbVolume ? 1 : obj.material.uniforms.volumeTexture.value.length,
        });

        interactionsHelper.update(config, changes, resolvedChanges, obj, K3D);

        commonUpdate(config, changes, resolvedChanges, obj, K3D);

        if (areAllChangesResolve(changes, resolvedChanges)) {
            return Promise.resolve({ json: config, obj });
        }
        return false;
    },
};
