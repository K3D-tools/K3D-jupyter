// three-gpu-pathtracer's blue-dither sampler (src/webgpu/nodes/rand/bluedither.wgsl.js) with its
// blue noise drawn from a seed: upstream draws it from Math.random once at import, so two page
// loads never produce the same image. The WGSL is upstream's, verbatim.
const THREE = require('three');
const { wgslTagFn } = require('three-mesh-bvh/webgpu');
const { rand4, rngInit, rngNextBounce } = require('three-gpu-pathtracer/src/webgpu/nodes/rand/sobol.wgsl.js');
const { BlueNoiseGenerator } = require('three-gpu-pathtracer/src/textures/blueNoise/BlueNoiseGenerator.js');

const { texture, vec4 } = THREE.TSL;

const BN_SIZE = 64;

// the library's own stable-noise LCG (GCC constants), as the WebGL backend matched it
function lcgRandom(seed) {
    let state = seed;

    return function () {
        state = (1103515245 * state + 12345) % 0x80000000;

        return state / (0x80000000 - 1);
    };
}

/**
 * The sampler of one path tracer. Every plot gets its own: with the offsets in one texture for
 * the page, a second plot redrew the noise of the first and its pinned seed no longer held.
 * @return {{setSeed: Function, random: Object, dispose: Function}}
 */
module.exports = function createSeededRandom() {
    const noiseData = new Float32Array(BN_SIZE * BN_SIZE);
    const noise = new THREE.DataTexture(noiseData, BN_SIZE, BN_SIZE, THREE.RedFormat, THREE.FloatType);

    noise.minFilter = THREE.NearestFilter;
    noise.magFilter = THREE.NearestFilter;

    /**
     * Redraws the per-pixel offsets: an integer pins them, null hands them to Math.random.
     * @param {number|null} seed
     */
    function setSeed(seed) {
        const generator = new BlueNoiseGenerator();

        generator.channels = 1;
        generator.size = BN_SIZE;
        generator.random = (seed === null || seed === undefined) ? Math.random : lcgRandom(seed);

        const { data, maxValue } = generator.generate();

        for (let i = 0; i < data.length; i++) {
            noise.image.data[i] = data[i] / maxValue;
        }

        noise.needsUpdate = true;
    }

    setSeed(null);

    const noiseNode = texture(noise);
    const pixelSeed = vec4(0).toVar('k3dBlueDitherSeed');

    const init = wgslTagFn/* wgsl */`
        fn k3dBlueDitherInitialize( globalSeed: u32, pixel: vec2u, pathIndex: u32, bounceIndex: u32 ) -> void {

            let coord = vec2i( pixel % vec2u( ${BN_SIZE}u ) );
            ${pixelSeed} = textureLoad( ${noiseNode}, coord, 0 );
            ${rngInit}( globalSeed, vec2u( 0 ), pathIndex, bounceIndex );

        }
    `;

    const nextBounce = wgslTagFn/* wgsl */`
        fn k3dBlueDitherNextBounce() -> void {

            ${rngNextBounce}();

        }
    `;

    const random4 = wgslTagFn/* wgsl */`
        fn k3dBlueDitherRand4( effect: u32 ) -> vec4f {

            let stratifiedSample = ${rand4}( effect );

            return fract( stratifiedSample + ${pixelSeed}.r );

        }
    `;

    const random3 = wgslTagFn/* wgsl */`
        fn k3dBlueDitherRand3( effect: u32 ) -> vec3f {

            return ${random4}( effect ).xyz;

        }
    `;

    const random2 = wgslTagFn/* wgsl */`
        fn k3dBlueDitherRand2( effect: u32 ) -> vec2f {

            return ${random4}( effect ).xy;

        }
    `;

    const random1 = wgslTagFn/* wgsl */`
        fn k3dBlueDitherRand1( effect: u32 ) -> f32 {

            return ${random4}( effect ).x;

        }
    `;

    return {
        setSeed,
        random: {
            rngInit: init,
            rngNextBounce: nextBounce,
            rand1: random1,
            rand2: random2,
            rand3: random3,
            rand4: random4,
        },
        dispose() {
            noise.dispose();
        },
    };
};
