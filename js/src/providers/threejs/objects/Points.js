const PointsMesh = require('./PointsMesh');
const PointsBillboard = require('./PointsBillboard');
const { baseColor, byShader } = require('../helpers/Fn');

const SHADERS = {
    dot: PointsBillboard, flat: PointsBillboard, '3d': PointsBillboard, mesh: PointsMesh,
};

function shaderName(shader) {
    const name = shader.toLowerCase();

    // pre-2.19 alias: specular folded into '3d', driven by roughness/metalness
    if (name === '3dspecular') {
        return '3d';
    }

    return SHADERS[name] ? name : 'flat';
}

/**
 * Loader strategy to handle Points object
 * @method Points
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @return {Object} 3D object ready to render
 */
module.exports = byShader(SHADERS, shaderName, (config) => {
    config.visible = typeof (config.visible) !== 'undefined' ? config.visible : true;
    config.color = typeof (config.color) !== 'undefined' ? config.color
        : baseColor(config, ['colors', 'attribute'], 0xff00);
    config.opacity = typeof (config.opacity) !== 'undefined' ? config.opacity : 1.0;
    config.point_size = typeof (config.point_size) !== 'undefined' ? config.point_size : 1.0;
    // normalised on the shared json, so the GUI dropdown sees a legal value
    config.shader = shaderName(typeof (config.shader) !== 'undefined' ? config.shader : '3d');
    config.opacity = Math.max(Math.min(config.opacity, 1.0), 0.0);
});
