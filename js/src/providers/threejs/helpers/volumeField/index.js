const { isChunked, createChunkedField } = require('../../../../core/lib/helpers/chunkedField');
const dense = require('./dense');
const sparse = require('./sparse');

// WebGPU guarantees this much on a 3D texture axis
const SAFE_3D_SIZE = 2048;

function maxSizeOf(K3D) {
    return (K3D && K3D.gpuInfo && K3D.gpuInfo.maxTexture3DSize) || SAFE_3D_SIZE;
}

/**
 * The fields of a volumetric object: dense volumes each in a texture of its own, or the one
 * volume its chunks describe. Objects sample a field and never ask which kind it is.
 * @param {Object} config the object's json
 * @param {Object} options linear, empty, hole (see sparse.js)
 * @param {Object} K3D
 * @return {Array}
 */
function createVolumeFields(config, options, K3D) {
    if (isChunked(config)) {
        return [sparse(createChunkedField(config), {
            linear: options.linear,
            empty: options.empty,
            hole: options.hole,
            maxSize: maxSizeOf(K3D),
        })];
    }

    const volumes = Array.isArray(config.volume) ? config.volume : [config.volume];

    return volumes.map((volume) => dense(volume, options.linear));
}

module.exports = {
    isChunked,
    createVolumeFields,
};
