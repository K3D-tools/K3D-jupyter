const THREE = require('three');
const { volumeTexture } = require('../Fn');

const { TSL } = THREE;

/**
 * A volume held whole in one 3D texture.
 * @param {Object} volume {data, shape: [z, y, x]} or [z, y, x, channels]
 * @param {Boolean} linear filter between voxels
 */
module.exports = function (volume, linear) {
    const texture = volumeTexture(volume.data, volume.shape, linear);

    return {
        sparse: false,
        shape: volume.shape,
        size: new THREE.Vector3(volume.shape[2], volume.shape[1], volume.shape[0]),
        texture,
        // what the field reads at a position on [0, 1]^3
        sample(coord) {
            return TSL.texture3D(texture).sample(coord);
        },
        dispose() {
            texture.dispose();
        },
    };
};
