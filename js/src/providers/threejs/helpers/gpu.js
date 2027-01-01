// GPU plumbing shared by the passes: one readback convention, viewports in K3D's bottom-left
// convention on targets, and full-screen quads for blits.
const THREE = require('three');

const { uniform } = THREE.TSL;

/**
 * The renderer's backend: WebGPU, or the WebGL2 fallback inside WebGPURenderer.
 * @param {THREE.WebGPURenderer} renderer
 * @returns {boolean}
 */
function isWebGPU(renderer) {
    return Boolean(renderer.backend && renderer.backend.isWebGPUBackend);
}

/**
 * Reads a whole render target texture, rows top-down and tightly packed on both backends:
 * WebGPU pads rows to 256 bytes and starts at the top, the fallback reads bottom-up.
 * @returns {Promise<TypedArray>}
 */
function readTarget(renderer, rt, textureIndex = 0) {
    const { width, height } = rt;
    const texture = rt.textures[textureIndex];

    return renderer.readRenderTargetPixelsAsync(rt, 0, 0, width, height, textureIndex).then((raw) => {
        const channels = texture.format === THREE.RedFormat ? 1 : 4;
        const rowLength = width * channels;
        const Ctor = raw.constructor;
        const out = new Ctor(rowLength * height);
        const webgpu = isWebGPU(renderer);
        const stride = webgpu ? Math.round(raw.length / height) : rowLength;
        // the padded stride: (height - 1) full rows plus one tight row
        const paddedStride = webgpu && height > 1
            ? (raw.length - rowLength) / (height - 1) : stride;

        for (let y = 0; y < height; y++) {
            const src = webgpu ? y * paddedStride : (height - 1 - y) * rowLength;

            out.set(raw.subarray(src, src + rowLength), y * rowLength);
        }

        return out;
    });
}

/**
 * Sets a target's viewport from K3D's convention: origin bottom-left, as WebGL had it.
 * WebGPURenderer reads the viewport off the bound target (setViewport is ignored there) and
 * counts rows from the top on both backends.
 */
function setTargetViewport(target, x, y, width, height) {
    target.viewport.set(x, target.height - y - height, width, height);
}

function setTargetScissor(target, x, y, width, height) {
    target.scissor.set(x, target.height - y - height, width, height);
}

/**
 * Turns {name: value} into {name: uniformNode}: a node's .value is the live value, so code that
 * writes material.uniforms.name.value keeps working against TSL materials.
 */
function nodeUniforms(values, types = {}) {
    const out = {};

    Object.keys(values).forEach((name) => {
        out[name] = types[name] ? uniform(values[name], types[name]) : uniform(values[name]);
    });

    return out;
}

/**
 * After an MRT pass on the WebGL2 backend. Its per-draw-buffer blending (blendFuncSeparatei) goes
 * around WebGLState's cache, so the next draw with the custom blending the cache last saw skips
 * gl.blendFuncSeparate and blends with whatever the MRT pass left (three r186).
 */
function forgetBlendState(renderer) {
    const { state } = renderer.backend;

    if (isWebGPU(renderer) || !state || !('currentBlendSrc' in state)) {
        return;
    }

    state.currentBlending = null;
    state.currentBlendEquation = null;
    state.currentBlendEquationAlpha = null;
    state.currentBlendSrc = null;
    state.currentBlendDst = null;
    state.currentBlendSrcAlpha = null;
    state.currentBlendDstAlpha = null;
    state.currentPremultipledAlpha = null;
}

/**
 * Plain 3D textures on WebGPU. Three gives every texture RENDER_ATTACHMENT and uploads a 3D one
 * slice by slice; on Dawn/D3D12 a render-target-capable volume samples up to 15x slower, and the
 * first partial write of a plain one triggers a lazy clear through a buffer the size of the
 * texture, which breaks the default maxBufferSize. So: no RENDER_ATTACHMENT on 3D textures and
 * one full write, which needs no clear. Nothing in K3D renders into or mipmaps a volume.
 */
function installPlain3DTextures(renderer) {
    const { backend } = renderer;

    if (!isWebGPU(renderer) || !backend.device) {
        return;
    }

    const { device } = backend;
    const createTexture = device.createTexture.bind(device);

    device.createTexture = (descriptor) => {
        if (descriptor.dimension === '3d') {
            descriptor.usage &= ~GPUTextureUsage.RENDER_ATTACHMENT;
        }

        return createTexture(descriptor);
    };

    const utils = backend.textureUtils;
    const { updateTexture } = utils;

    utils.updateTexture = function (texture, options) {
        const whole = texture.isData3DTexture && texture.mipmaps.length === 0
            && !(texture.layerUpdates && texture.layerUpdates.size > 0);

        if (!whole) {
            return updateTexture.call(this, texture, options);
        }

        const data = backend.get(texture);

        if (data.textureDescriptorGPU === undefined) {
            return undefined;
        }

        const { image } = options;
        const bytesPerRow = image.width * this._getBytesPerTexel(data.textureDescriptorGPU.format);

        return device.queue.writeTexture(
            { texture: data.texture },
            image.data,
            { offset: 0, bytesPerRow, rowsPerImage: image.height },
            { width: image.width, height: image.height, depthOrArrayLayers: image.depth },
        );
    };
}

// the largest power of two keeping the values inside a half float, whose precision is relative
function halfFloatGain(data) {
    let max = 0;

    for (let i = 0; i < data.length; i++) {
        const value = Math.abs(data[i]);

        if (value > max && value < Infinity) {
            max = value;
        }
    }

    return max > 0 ? 2 ** (15 - Math.ceil(Math.log2(max))) : 1;
}

function toHalfFloats(data, gain) {
    const out = new Uint16Array(data.length);

    for (let i = 0; i < data.length; i++) {
        const value = data[i] * gain;

        if (value === Infinity || value === -Infinity) {
            out[i] = value > 0 ? 0x7C00 : 0xFC00;
        } else {
            out[i] = THREE.DataUtils.toHalfFloat(value);
        }
    }

    return out;
}

/**
 * Filtered float32 data on a device without float32-filterable (phones, mostly): three reads such a
 * texture unfiltered, and a 3D one not at all. A shader that is about to read one gets it as half
 * floats, scaled into their range, and scales the sample back.
 */
function installHalfFloatData(renderer) {
    const { backend } = renderer;

    if (!isWebGPU(renderer) || renderer.hasFeature('float32-filterable')) {
        return;
    }

    const createNodeBuilder = backend.createNodeBuilder.bind(backend);

    const gainOf = (texture) => {
        if (texture.type === THREE.FloatType && texture.magFilter === THREE.LinearFilter
            && (texture.isData3DTexture || texture.isDataTexture)) {
            const { data } = texture.image;
            const gain = halfFloatGain(data);

            texture.userData.k3dFloats = { data, gain };
            texture.image.data = toHalfFloats(data, gain);
            texture.type = THREE.HalfFloatType;
            texture.needsUpdate = true;
        }

        return texture.userData.k3dFloats ? texture.userData.k3dFloats.gain : 1;
    };

    backend.createNodeBuilder = (object, owner) => {
        const builder = createNodeBuilder(object, owner);
        const { getUniformFromNode } = builder;
        let nested = false;

        // the binding is laid out here, with a sampler only for a type the device can filter
        builder.getUniformFromNode = function (node, ...rest) {
            if (node.value && node.value.isTexture) {
                gainOf(node.value);
            }

            return getUniformFromNode.call(this, node, ...rest);
        };

        ['generateTexture', 'generateTextureLevel', 'generateTextureGrad', 'generateTextureBias',
            'generateTextureLoad'].forEach((name) => {
            const generate = builder[name];

            builder[name] = function (texture, ...rest) {
                const gain = gainOf(texture);

                // these call one another
                if (nested || gain === 1) {
                    return generate.call(this, texture, ...rest);
                }

                nested = true;

                try {
                    return `( ${generate.call(this, texture, ...rest)} * ${(1 / gain).toExponential()} )`;
                } finally {
                    nested = false;
                }
            };
        });

        return builder;
    };
}

// values of a data texture as K3D got them, whatever the device made of them
function textureData(texture) {
    return texture.userData.k3dFloats ? texture.userData.k3dFloats.data : texture.image.data;
}

// what the samples of a screenshot are summed in: float32, where the device can blend it
function accumulationType(renderer) {
    const blendable = isWebGPU(renderer)
        ? renderer.hasFeature('float32-blendable')
        : renderer.backend.extensions.has('EXT_float_blend');

    return blendable ? THREE.FloatType : THREE.HalfFloatType;
}

module.exports = {
    installHalfFloatData,
    textureData,
    accumulationType,
    isWebGPU,
    installPlain3DTextures,
    forgetBlendState,
    readTarget,
    setTargetViewport,
    setTargetScissor,
    nodeUniforms,
};
