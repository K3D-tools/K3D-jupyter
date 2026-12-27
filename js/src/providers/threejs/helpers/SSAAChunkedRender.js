// These jitter vectors are specified in integers because it is easier.
// I am assuming a [-8,8) integer grid, but it needs to be mapped onto [-0.5,0.5)
// before being used, thus these integers need to be scaled by 1/16.
//
// Sample patterns reference:
// https://msdn.microsoft.com/en-us/library/windows/desktop/ff476218%28v=vs.85%29.aspx?f=255&MSPPError=-2147217396

const THREE = require('three');
const { readTarget } = require('./gpu');
const { createAccumulate } = require('../initializers/passes/blit');

const JitterVectors = [
    [
        [0, 0],
    ],
    [
        [4, 4], [-4, -4],
    ],
    [
        [-2, -6], [6, -2], [-6, 2], [2, 6],
    ],
    [
        [1, -3], [-1, 3], [5, 1], [-3, -5],
        [-5, 5], [-7, -1], [3, 7], [7, -7],
    ],
    [
        [1, 1], [-1, -3], [-3, 2], [4, -1],
        [-5, -2], [2, 5], [5, 3], [3, -5],
        [-2, 6], [0, -7], [-4, -6], [-6, 4],
        [-8, 0], [7, -4], [6, 7], [-7, -8],
    ],
    [
        [-4, -7], [-7, -5], [-3, -5], [-5, -4],
        [-1, -4], [-2, -2], [-6, -1], [-4, 0],
        [-7, 1], [-1, 2], [-6, 3], [-3, 3],
        [-7, 6], [-3, 6], [-5, 7], [-1, 7],
        [5, -7], [1, -6], [6, -5], [4, -4],
        [2, -3], [7, -2], [1, -1], [4, -1],
        [2, 1], [6, 2], [0, 4], [4, 4],
        [2, 5], [7, 5], [5, 6], [3, 7],
    ],
];

// Blending leaves a render target premultiplied, and ImageData - which is what every one of
// these arrays becomes - is straight alpha. Without this a half-transparent red over white
// composites to 0.75 instead of 1.0 in the red channel.
function unpremultiply(image) {
    for (let i = 0; i < image.length; i += 4) {
        const a = image[i + 3];

        if (a > 0 && a < 255) {
            const scale = 255.0 / a;

            image[i] = Math.round(image[i] * scale);
            image[i + 1] = Math.round(image[i + 1] * scale);
            image[i + 2] = Math.round(image[i + 2] * scale);
        }
    }

    return image;
}

// straight-alpha bytes, rows top-down, from a premultiplied float accumulation
function getArrayFromRenderTarget(renderer, rt) {
    return readTarget(renderer, rt).then((raw) => {
        const array = raw instanceof Uint16Array ? Float32Array.from(raw, THREE.DataUtils.fromHalfFloat) : raw;
        const image = new Uint8ClampedArray(rt.width * rt.height * 4);

        for (let i = 0; i < array.length; i += 4) {
            const a = array[i + 3];
            const scale = a > 0.0 ? 1.0 / a : 0.0;

            image[i] = Math.floor(array[i] * scale * 256.0);
            image[i + 1] = Math.floor(array[i + 1] * scale * 256.0);
            image[i + 2] = Math.floor(array[i + 2] * scale * 256.0);
            image[i + 3] = Math.floor(a * 256.0);
        }

        return image;
    });
}

module.exports = function (renderer, scene, camera, rt, fullWidth, fullHeight, chunkHeights, sampleLevel, render) {
    const jitterOffsets = JitterVectors[Math.max(0, Math.min(sampleLevel, 5))];
    const { autoClear } = renderer;
    const accumulate = createAccumulate();
    const sampleRenderTarget = new THREE.RenderTarget(rt.width, rt.height, {
        minFilter: THREE.LinearFilter,
        magFilter: THREE.LinearFilter,
        format: THREE.RGBAFormat,
    });

    renderer.autoClear = false;

    const oldClearColor = new THREE.Color();
    renderer.getClearColor(oldClearColor);

    const oldClearAlpha = renderer.getClearAlpha();

    const baseSampleWeight = 1.0 / jitterOffsets.length;
    const roundingRange = 1 / 32;

    accumulate.source.value = sampleRenderTarget.texture;

    // clear() ignores the scissor on WebGPU, so the accumulator is cleared once, not per chunk
    renderer.setRenderTarget(rt);
    renderer.setClearColor(0x000000, 0.0);
    renderer.clear();

    let p = Promise.resolve();

    // Every chunk is rendered through the SAME projection an unchunked render uses, and is
    // selected by scissor instead: a per-chunk sub-frustum is a different projection matrix,
    // and float32 rasterisation then rounds a fraction of vertical positions onto a different
    // subpixel, so the strips did not reassemble into the image a single pass draws. The
    // targets carry both the rect (rows from the top) and the test.
    chunkHeights.forEach((c, chunkIndex) => {
        p = p.then(() => {
            const { width } = rt;
            const height = c[1];
            // one chunk covers the target: the test would be a per-fragment no-op
            const chunked = chunkHeights.length > 1;

            // three r187 takes the test from the bound target; the renderer's flag is the canvas's
            [rt, sampleRenderTarget].forEach((target) => {
                target.scissor.set(0, c[0], width, height);
                target.scissorTest = chunked;
            });

            for (let i = 0; i < jitterOffsets.length; i++) {
                const jitterOffset = jitterOffsets[i];

                camera.setViewOffset(
                    fullWidth,
                    fullHeight,
                    jitterOffset[0] * 0.0625,
                    jitterOffset[1] * 0.0625, // 0.0625 = 1 / 16
                    width,
                    fullHeight,
                );

                let sampleWeight = baseSampleWeight;
                const uniformCenteredDistribution = (-0.5 + (i + 0.5) / jitterOffsets.length);
                sampleWeight += roundingRange * uniformCenteredDistribution;

                accumulate.weight.value = sampleWeight;

                renderer.setClearColor(0x000000, 0);
                renderer.setRenderTarget(sampleRenderTarget);
                renderer.clear();
                render(scene, camera, sampleRenderTarget);

                renderer.setRenderTarget(rt);
                accumulate.quad.render(renderer);
            }

            [rt, sampleRenderTarget].forEach((target) => {
                target.scissor.set(0, 0, target.width, target.height);
                target.scissorTest = false;
            });
        });

        // one macrotask between chunks, none after the last - nothing follows it but the readback
        if (chunkIndex < chunkHeights.length - 1) {
            p = p.then(() => new Promise((chunkResolve) => {
                setTimeout(chunkResolve, 0);
            }));
        }
    });

    return p.then(() => {
        if (camera.clearViewOffset) {
            camera.clearViewOffset();
        }

        renderer.autoClear = autoClear;
        renderer.setClearColor(oldClearColor, oldClearAlpha);

        // one readback of the whole target: each chunk was scissored into its own rows of it
        return getArrayFromRenderTarget(renderer, rt);
    }).then((image) => {
        sampleRenderTarget.dispose();
        accumulate.quad.material.dispose();

        return image;
    });
};

module.exports.unpremultiply = unpremultiply;
