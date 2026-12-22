// Rewrites the pow() calls in three-gpu-pathtracer's WGSL whose base can be negative, and two
// dispersion bugs (see the entries).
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
    'PathTracerMegaKernel.js': [
        {
            // Not a pow() either: the coverage of a path seen through transmissive surfaces is one
            // minus its average throughput, and samples are blended weighted by that coverage. A
            // dispersive path's throughput carries its wavelength's colour weight (average ~0.75 in
            // the green, above 1 at the blue and red ends), so the blue and red samples got no
            // coverage and dropped out of the blend: clear dispersive glass came out green. The
            // coverage is taken from the throughput without that weight.
            from: '\t\t\t\t\t\t\t\tlet avg = saturate( dot( throughputColor, vec3f( 1.0 / 3.0 ) ) );',
            to: '\t\t\t\t\t\t\t\tvar avgThroughput = dot( throughputColor, vec3f( 1.0 / 3.0 ) );\n'
                + "\t\t\t\t\t\t\t\t${ ifFeature( 'TRANSMISSION' )/* wgsl */`\n"
                + '\t\t\t\t\t\t\t\t\tif ( dispersionWavelength > 0.0 ) {\n'
                + '\t\t\t\t\t\t\t\t\t\tlet spectralWeight = dot( ${ dispersionColorWeightFunc }( dispersionWavelength ), vec3f( 1.0 / 3.0 ) );\n'
                + '\t\t\t\t\t\t\t\t\t\tavgThroughput /= max( spectralWeight, 1e-6 );\n'
                + '\t\t\t\t\t\t\t\t\t}\n'
                + '\t\t\t\t\t\t\t\t` }\n'
                + '\t\t\t\t\t\t\t\tlet avg = saturate( avgThroughput );',
            count: 1,
        },
    ],
    'material.wgsl.js': [
        {
            // Not a pow(): the hero wavelength's random number. Every Sobol effect shares the
            // sample index, and the top bit of each is the index's lowest bit flipped by a
            // constant, so the wavelength's half of the spectrum was tied to the first
            // reflect-or-refract choice and the Russian roulette - a dispersive gem came out
            // green or magenta at any dispersion. Hashing the number keeps it uniform and
            // breaks the tie.
            from: '\t\tlet r = WAVELENGTH_FIT_N * rand + WAVELENGTH_FIT_Y0;',
            to: '\t\tvar h = u32( rand * 16777216.0 ) * 0x9E3779B9u;\n'
                + '\t\th ^= h >> 16u; h *= 0x85ebca6bu; h ^= h >> 13u; h *= 0xc2b2ae35u; h ^= h >> 16u;\n'
                + '\t\tlet u = f32( h >> 8u ) / 16777216.0;\n'
                + '\t\tlet r = WAVELENGTH_FIT_N * u + WAVELENGTH_FIT_Y0;',
            count: 1,
        },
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

    if (!PATCHES[name]) {
        throw new Error(`wgsl_pow_loader: no patch is listed for ${this.resourcePath}`);
    }

    PATCHES[name].forEach(({ from, to, count }) => {
        const found = patched.split(from).length - 1;

        if (found !== count) {
            throw new Error(`wgsl_pow_loader: expected ${count} of "${from}" in ${this.resourcePath}, `
                + `found ${found} - three-gpu-pathtracer changed; check the patch is still needed`);
        }

        patched = patched.split(from).join(to);
    });

    return patched;
};
