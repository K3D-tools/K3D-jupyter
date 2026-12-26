// What create() and update() of the mesh and field objects share, one copy per property.
const THREE = require('three');
const { createCanvasGradient } = require('../../../core/lib/helpers/colorMap');
const { filterableScalarData } = require('./nodes');
const { computeFiniteBounds, currentValue } = require('./Fn');

const WHITE = [0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];

function hasData(field) {
    return Boolean(field && field.data && field.data.length > 0);
}

function isChanged(changes, key) {
    return typeof (changes[key]) !== 'undefined' && !(changes[key] && changes[key].timeSeries);
}

/**
 * The strip an object reads its colour and alpha from.
 * @param {Object} colorMap
 * @param {Object} opacityFunction may be empty
 * @param {Object} options dim: axes of the map; ramp: without an opacity function the alpha rises
 * from 0 to 1 along the map, instead of staying 1; rgb: the data is the colour, only alpha is read
 */
function colormapCanvas(colorMap, opacityFunction, options) {
    const colors = options.rgb ? WHITE : colorMap.data;
    let alpha = hasData(opacityFunction) ? opacityFunction.data : null;

    if (alpha === null && options.ramp) {
        alpha = [colors[0], 0.0, colors[colors.length - 4], 1.0];
    }

    return createCanvasGradient(colors, 1024, options.dim || 1, alpha);
}

function createColormap(config, options = {}) {
    const texture = new THREE.CanvasTexture(
        colormapCanvas(config.color_map, config.opacity_function, options),
        THREE.UVMapping,
        THREE.ClampToEdgeWrapping,
        THREE.ClampToEdgeWrapping,
        THREE.NearestFilter,
        THREE.NearestFilter,
    );

    texture.userData.k3dAlpha = hasData(config.opacity_function);
    texture.needsUpdate = true;

    return texture;
}

/**
 * Redraws the strip for a changed color_map or opacity_function. Both stay unresolved, which
 * rebuilds the object, when the map is gone or when the change turns blending on or off.
 */
function updateColormap(config, changes, resolvedChanges, texture, options = {}) {
    const keys = ['color_map', 'opacity_function'].filter((key) => isChanged(changes, key));

    if (keys.length === 0) {
        return;
    }

    const colorMap = currentValue(config, changes, 'color_map');
    const opacityFunction = currentValue(config, changes, 'opacity_function');

    if ((!options.rgb && !hasData(colorMap))
        || (!options.ramp && hasData(opacityFunction) !== Boolean(texture.userData.k3dAlpha))) {
        return;
    }

    texture.image = colormapCanvas(colorMap, opacityFunction, options);
    texture.needsUpdate = true;

    keys.forEach((key) => {
        resolvedChanges[key] = null;
    });
}

/**
 * New values in a data texture of the same type and size; false when it takes a new texture.
 * @param {THREE.Texture} texture
 * @param {Object} field {data, shape}, x last
 */
function replaceTextureData(texture, field) {
    const data = filterableScalarData(field.data);
    const { image } = texture;
    const sizes = (texture.isData3DTexture ? [image.depth] : []).concat(image.height, image.width);

    if (image.data.constructor !== data.constructor || image.data.length !== data.length
        || !sizes.every((size, axis) => size === field.shape[axis])) {
        return false;
    }

    image.data = data;
    texture.needsUpdate = true;

    return true;
}

// bounds and, while the object is picked, its tree: whatever follows from moved vertices
function refreshBounds(geometry) {
    computeFiniteBounds(geometry);

    if (geometry.boundsTree) {
        geometry.boundsTree.refit();
    }
}

module.exports = {
    hasData,
    isChanged,
    createColormap,
    updateColormap,
    replaceTextureData,
    refreshBounds,
};
