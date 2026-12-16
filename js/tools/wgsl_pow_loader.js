// Rewrites the pow() calls in three-gpu-pathtracer's WGSL whose base can be negative.
//
// WGSL (like SPIR-V) leaves pow(x, y) undefined for x < 0, and implementations differ: GPUs and
// Chrome's own SwiftShader return x * x for an exponent of 2, SwiftShader built with its LLVM
// backend - the one the test image runs on - computes exp2(y * log2(x)) and returns NaN. The one
// that mattered is iorToF0: inside a refracting solid eta is the IOR, (1 - eta) / (1 + eta) is
// negative, and the NaN f0 poisoned the lobe weights through a 0 * NaN, so every path ended at
// the exit and glass rendered black there (the gltf_ring gems, cinematic/mesh_transmission).
// The rest are the same pattern: a squared ratio that can be negative, and Schlick's
// pow(1 - cos, 5) once rounding puts cos a hair above 1.
//
// Each replacement must match exactly as often as listed, so a tracer upgrade that moves the
// code fails the build here instead of quietly shipping the undefined form again. Drop an entry
// once three-gpu-pathtracer fixes it upstream.
const path = require('path');

const PATCHES = {
    'utils.wgsl.js': [
        {
            from: 'return pow( ( 1 - ior ) / ( 1 + ior ), 2 );',
            to: 'let r = ( 1.0 - ior ) / ( 1.0 + ior );\n\t\treturn r * r;',
            count: 1,
        },
        {
            from: 'return pow( ( transmittedIor - incidentIor ) / ( transmittedIor + incidentIor ), 2 );',
            to: 'let r = ( transmittedIor - incidentIor ) / ( transmittedIor + incidentIor );\n\t\treturn r * r;',
            count: 1,
        },
        {
            from: 'pow( 1.0 - cosine, 5.0 )',
            to: 'pow( max( 1.0 - cosine, 0.0 ), 5.0 )',
            count: 3,
        },
    ],
    'material.wgsl.js': [
        {
            from: 'pow( outsideIor / iridescenceIor, 2.0 ) * ( 1.0 - pow( cosTheta1, 2.0 ) )',
            to: '( outsideIor / iridescenceIor ) * ( outsideIor / iridescenceIor ) * ( 1.0 - cosTheta1 * cosTheta1 )',
            count: 1,
        },
    ],
};

module.exports = function wgslPowLoader(source) {
    const name = path.basename(this.resourcePath);
    let patched = source;

    (PATCHES[name] || []).forEach(({ from, to, count }) => {
        const found = patched.split(from).length - 1;

        if (found !== count) {
            throw new Error(`wgsl_pow_loader: expected ${count} of "${from}" in ${this.resourcePath}, `
                + `found ${found} - three-gpu-pathtracer changed; check the patch is still needed`);
        }

        patched = patched.split(from).join(to);
    });

    return patched;
};
