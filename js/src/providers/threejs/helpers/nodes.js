// TSL building blocks shared by K3D's materials: colormap lookups and scalar textures.
const THREE = require('three');

const {
    vec2, float, select, uniform, texture, texture3D,
} = THREE.TSL;

/**
 * A scalar onto [0, 1] of a colormap; a zero-width range is the map's middle, not Inf/NaN.
 */
function scaleToRange(value, lo, hi) {
    return select(hi.notEqual(lo), float(value).sub(lo).div(hi.sub(lo)), float(0.5));
}

/**
 * The colormap texel for a value already on [0, 1]; the map is a 1-pixel-high strip.
 */
function colormapAt(colormap, t) {
    return colormap.sample(vec2(t, 0.5));
}

/**
 * A texture node whose .value can be null: an empty value is a white placeholder, so code that
 * clears a map keeps working against a node that must always hold a texture.
 */
function nullableTexture(value, uvNode, placeholder) {
    const node = uvNode ? texture(value || placeholder, uvNode) : texture(value || placeholder);

    return {
        node,
        uniform: {
            get value() {
                return node.value === placeholder ? null : node.value;
            },
            set value(v) {
                node.value = v || placeholder;
            },
        },
    };
}

/**
 * Data a 3D texture can be sampled from with filtering on every backend: WebGPU samples
 * integer formats only with textureLoad (nearest) and needs float32-filterable for float32,
 * so integers other than 8-bit become float32. 8-bit stays normalised, as WebGL had it.
 */
function filterableScalarData(data) {
    if (data instanceof Uint8Array || data instanceof Float32Array) {
        return data;
    }

    // Uint16Array is not here: K3D's Float16Array is a Uint16Array of half-float bits
    if (data instanceof Int16Array || data instanceof Int32Array
        || data instanceof Uint32Array || data instanceof Float64Array) {
        return Float32Array.from(data);
    }

    return data;
}

/**
 * What the depth buffer holds for a fragment at view-space z, in the renderer's encoding:
 * three writes this for its own materials, so a material computing its own surface (an
 * impostor) depth-tests against them only through the same formula.
 */
const depthFromViewZ = THREE.TSL.Fn(([viewZ], builder) => {
    const { renderer, camera } = builder;
    const { cameraNear, cameraFar } = THREE.TSL;

    if (renderer.logarithmicDepthBuffer === true) {
        return THREE.TSL.viewZToLogarithmicDepth(viewZ, cameraNear, cameraFar);
    }

    // the renderer's flag: a camera is marked reversed only once it is rendered, after an early compile
    if (renderer.reversedDepthBuffer === true || (camera && camera.reversedDepth === true)) {
        return THREE.TSL.viewZToReversedPerspectiveDepth(viewZ, cameraNear, cameraFar);
    }

    return THREE.TSL.viewZToPerspectiveDepth(viewZ, cameraNear, cameraFar);
});

// window depth as WebGL's gl_FragCoord.z had it: what the peel and AO targets store
const windowDepth = (viewZ) => THREE.TSL.viewZToPerspectiveDepth(viewZ, THREE.TSL.cameraNear, THREE.TSL.cameraFar);

module.exports = {
    depthFromViewZ,
    windowDepth,
    scaleToRange,
    colormapAt,
    nullableTexture,
    filterableScalarData,
    uniform,
    texture3D,
};
