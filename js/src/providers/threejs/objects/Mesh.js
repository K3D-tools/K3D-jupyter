const MeshStandard = require('./MeshStandard');
const MeshVolume = require('./MeshVolume');
const { currentValue } = require('../helpers/Fn');
const { hasData } = require('../helpers/liveFields');

/**
 * Loader strategy to handle Mesh object
 * @method Line
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @return {Object} 3D object ready to render
 */

// the two are different materials: a mesh that turns from one into the other is rebuilt
function isMeshVolume(config, changes = {}) {
    const colorRange = currentValue(config, changes, 'color_range');

    return ['volume', 'volume_bounds', 'color_map'].every((key) => hasData(currentValue(config, changes, key)))
        && Boolean(colorRange && colorRange.length > 0);
}

module.exports = {
    create(config, K3D) {
        config.visible = typeof (config.visible) !== 'undefined' ? config.visible : true;

        if (isMeshVolume(config)) {
            return MeshVolume.create(config, K3D).then((object) => {
                object.userData.k3dMeshVolume = true;

                return object;
            });
        }
        return MeshStandard.create(config, K3D);
    },

    update(config, changes, obj, K3D) {
        const volume = isMeshVolume(config, changes);

        if (volume !== Boolean(obj.userData.k3dMeshVolume)) {
            return false;
        }

        if (volume) {
            return MeshVolume.update(config, changes, obj, K3D);
        }
        return MeshStandard.update(config, changes, obj, K3D);
    },
};
