const TextureImage = require('./TextureImage');
const TextureData = require('./TextureData');
const { currentValue } = require('../helpers/Fn');

function isImage(config, changes = {}) {
    return Boolean(currentValue(config, changes, 'file_format') && currentValue(config, changes, 'binary'));
}

/**
 * Loader strategy to handle Texture object
 * @method Line
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @return {Object} 3D object ready to render
 */
module.exports = {
    create(config, K3D) {
        config.visible = typeof (config.visible) !== 'undefined' ? config.visible : true;

        if (isImage(config)) {
            return TextureImage.create(config, K3D);
        }
        return TextureData.create(config, K3D);
    },

    update(config, changes, obj, K3D) {
        const image = isImage(config, changes);

        // only the data kind has uniforms: a texture that turns into the other kind is rebuilt
        if (image === Boolean(obj.material.uniforms)) {
            return false;
        }

        if (image) {
            return TextureImage.update(config, changes, obj, K3D);
        }
        return TextureData.update(config, changes, obj, K3D);
    },
};
