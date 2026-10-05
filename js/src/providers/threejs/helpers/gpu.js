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

module.exports = {
    isWebGPU,
    forgetBlendState,
    readTarget,
    setTargetViewport,
    setTargetScissor,
    nodeUniforms,
};
