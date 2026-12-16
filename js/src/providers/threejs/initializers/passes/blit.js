// Full-screen passes of the raster pipeline, in TSL: the tone curve, the SSAA accumulation and
// the copy of the finished frame onto the canvas.
const THREE = require('three');

const {
    Fn, If, Discard, vec3, vec4, float, int, texture, uniform, screenUV, select,
    agxToneMapping, acesFilmicToneMapping,
} = THREE.TSL;

const placeholder = new THREE.DataTexture(new Uint8Array(4), 1, 1);

placeholder.needsUpdate = true;

function quadMaterial(fragment, blending) {
    const material = new THREE.NodeMaterial();

    material.fragmentNode = fragment;
    material.transparent = true;
    material.depthTest = false;
    material.depthWrite = false;
    material.premultipliedAlpha = false;
    material.blending = THREE.CustomBlending;
    material.blendEquation = THREE.AddEquation;
    material.blendEquationAlpha = THREE.AddEquation;
    Object.assign(material, blending);

    return material;
}

/**
 * The curve on straight colour; the mode is a uniform, so switching it recompiles nothing.
 * @param {Node} rgb
 * @param {Node} mode 0 none, 1 AgX, 2 ACES
 */
const k3dToneMap = Fn(([input, mode]) => {
    const exposure = float(1.0);
    // used by every branch: built inside the first one otherwise, and the others read zero
    const rgb = vec3(input).toVar();

    const aces = select(mode.equal(int(2)), acesFilmicToneMapping(rgb, exposure), rgb);

    return select(mode.equal(int(1)), agxToneMapping(rgb, exposure), aces);
});

/**
 * Source to destination through the tone curve, over what the destination holds. Reads the
 * source at the same pixel: the intermediate target mirrors the destination 1:1.
 * @param {Object} toneMappingMode a uniform node, shared with every curve in the pipeline
 */
function createToneBlit(toneMappingMode) {
    const source = texture(placeholder, screenUV);
    const premultiplied = uniform(1, 'int');
    const fragment = Fn(() => {
        const color = source.toVar();

        If(color.a.equal(0.0), () => {
            Discard();
        });

        const straight = select(premultiplied.equal(int(1)), color.rgb.div(color.a), color.rgb);

        return vec4(k3dToneMap(straight, toneMappingMode).mul(color.a), color.a);
    })();

    const material = quadMaterial(fragment, {
        blendSrc: THREE.OneFactor,
        blendDst: THREE.OneMinusSrcAlphaFactor,
        blendSrcAlpha: THREE.OneFactor,
        blendDstAlpha: THREE.OneMinusSrcAlphaFactor,
    });

    return {
        quad: new THREE.QuadMesh(material),
        source,
        premultiplied,
    };
}

/**
 * weight x source added into the destination: one jitter sample of the SSAA accumulation.
 * Needs a blendable float target (float32-blendable on WebGPU).
 */
function createAccumulate() {
    const source = texture(placeholder, screenUV);
    const weight = uniform(1.0);
    const material = quadMaterial(source.mul(weight), {
        blendSrc: THREE.OneFactor,
        blendDst: THREE.OneFactor,
        blendSrcAlpha: THREE.OneFactor,
        blendDstAlpha: THREE.OneFactor,
    });

    return {
        quad: new THREE.QuadMesh(material),
        source,
        weight,
    };
}

/**
 * The finished frame onto the canvas, replacing what is there.
 */
function createPresent() {
    const source = texture(placeholder, screenUV);
    const material = quadMaterial(source, {
        blendSrc: THREE.OneFactor,
        blendDst: THREE.ZeroFactor,
        blendSrcAlpha: THREE.OneFactor,
        blendDstAlpha: THREE.ZeroFactor,
    });

    return {
        quad: new THREE.QuadMesh(material),
        source,
    };
}

module.exports = {
    k3dToneMap,
    createToneBlit,
    createAccumulate,
    createPresent,
    placeholder,
};
