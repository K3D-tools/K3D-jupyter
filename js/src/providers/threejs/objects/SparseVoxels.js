const VoxelsHelper = require('../helpers/Voxels');

function voxelKey(config, x, y, z) {
    const size = config.space_size.data;

    return (z * size[1] + y) * size[0] + x;
}

function K3DVoxelsMap(config) {
    let newArray;

    this._map = new Map();

    // the counterpart of VoxelsGroup.setEdited: here the sparse array has to be kept in step
    this.setEdited = function (x, y, z, value) {
        return this.set(x, y, z, value, true);
    };

    this.set = function (x, y, z, value, updateSparseVoxels) {
        const v = config.sparse_voxels.data;

        // [z][y][x]: the row stride is the width and the slice stride is width * height
        this._map.set(voxelKey(config, x, y, z), value);

        if (updateSparseVoxels) {
            // a voxel may be listed more than once
            const rows = [];

            for (let i = 0; i < v.length; i += 4) {
                if (v[i] === x && v[i + 1] === y && v[i + 2] === z) {
                    rows.push(i);
                }
            }

            if (rows.length > 0 && value !== 0) {
                rows.forEach((i) => { v[i + 3] = value; });
            } else if (rows.length > 0) {
                newArray = new v.constructor(v.length - 4 * rows.length);

                [-4, ...rows].forEach((row, k) => {
                    newArray.set(v.subarray(row + 4, k < rows.length ? rows[k] : v.length), row + 4 - 4 * k);
                });
                config.sparse_voxels.data = newArray;
                config.sparse_voxels.shape[0] -= rows.length;
            } else if (value !== 0) {
                newArray = new v.constructor(v.length + 4);

                newArray.set(v);
                newArray.set([x, y, z, value], v.length);
                config.sparse_voxels.data = newArray;
                config.sparse_voxels.shape[0]++;
            }
        }
    };

    this.get = function (x, y, z) {
        return this._map.get(voxelKey(config, x, y, z));
    };
}

/**
 * Loader strategy to handle SparseVoxels object
 * @method Voxel
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @param {Object} K3D
 */
module.exports = {
    create(config, K3D) {
        const v = config.sparse_voxels.data;
        const voxels = new K3DVoxelsMap(config);
        let i;

        for (i = 0; i < v.length; i += 4) {
            voxels.set(v[i], v[i + 1], v[i + 2], v[i + 3], false);
        }

        return VoxelsHelper.create(
            config,
            VoxelsHelper.generateRegularChunks(
                32,
                [config.space_size.data[2], config.space_size.data[1], config.space_size.data[0]],
                voxels,
            ),
            config.space_size.data,
            K3D,
        );
    },

    update(config, changes, obj, K3D) {
        return VoxelsHelper.update(config, changes, obj, K3D);
    },
};
