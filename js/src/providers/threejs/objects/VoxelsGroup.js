const VoxelsHelper = require('../helpers/Voxels');
const _ = require('../../../lodash');

function K3DVoxelsMap(group) {
    const cx = group.coord.data[0];
    const cy = group.coord.data[1];
    const cz = group.coord.data[2];
    const sx = group.voxels.shape[2];
    const sy = group.voxels.shape[1];
    const sz = group.voxels.shape[0];
    const { data } = group.voxels;

    function dist(a) {
        let dx = group.coord.data[0] - a.offset[0];
        let dy = group.coord.data[1] - a.offset[1];
        let dz = group.coord.data[2] - a.offset[2];

        dx = (dx < 0 ? 1000 : dx);
        dy = (dy < 0 ? 1000 : dy);
        dz = (dz < 0 ? 1000 : dz);

        return dx + dy + dz;
    }

    this.neighbours = [];
    this.data = data;

    // what an edit in the browser means here: write the voxel wherever it lives, neighbouring
    // chunks included. SparseVoxels has its own, because the fifth argument of set() means the
    // opposite thing there and one call site cannot pass the same flag to both.
    this.setEdited = function (x, y, z, value) {
        return this.set(x, y, z, value, false);
    };

    this.set = function (x, y, z, value, skipSearchingNeighbours) {
        const lx = x - cx;
        const ly = y - cy;
        const lz = z - cz;

        if (lx >= 0 && lx < sx
            && ly >= 0 && ly < sy
            && lz >= 0 && lz < sz) {
            this.data[(lz * sy + ly) * sx + lx] = value;
        } else if (!skipSearchingNeighbours) {
            for (let i = 0; i < this.neighbours.length; i++) {
                if (this.neighbours[i].voxels.set(x, y, z, value, true)) {
                    return true;
                }
            }
        }

        return true;
    };

    this.get = function (x, y, z, skipSearchingNeighbours) {
        const lx = x - cx;
        const ly = y - cy;
        const lz = z - cz;

        if (lx >= 0 && lx < sx
            && ly >= 0 && ly < sy
            && lz >= 0 && lz < sz) {
            return this.data[(lz * sy + ly) * sx + lx];
        }
        if (!skipSearchingNeighbours) {
            for (let i = 0; i < this.neighbours.length; i++) {
                const v = this.neighbours[i].voxels.get(x, y, z, true);

                if (v !== -1) {
                    return v;
                }
            }
        }

        return -1;
    };

    this.setNeighbours = function (list, chunk) {
        this.neighbours = list.reduce((p, v) => {
            if (v.id === chunk.id) {
                return p;
            }

            const wx = Math.max(group.coord.data[0] + group.voxels.shape[2], v.offset[0] + v.size[0])
                - Math.min(group.coord.data[0], v.offset[0]);

            const wy = Math.max(group.coord.data[1] + group.voxels.shape[1], v.offset[1] + v.size[1])
                - Math.min(group.coord.data[1], v.offset[1]);

            const wz = Math.max(group.coord.data[2] + group.voxels.shape[0], v.offset[2] + v.size[2])
                - Math.min(group.coord.data[2], v.offset[2]);

            const rx = group.voxels.shape[2] + v.size[0];
            const ry = group.voxels.shape[1] + v.size[1];
            const rz = group.voxels.shape[0] + v.size[2];

            if (wx <= rx && wy <= ry && wz <= rz) {
                if ((wx === rx) && (wy === ry) && (wz === rz)) {
                    return p;
                }

                p.push(v);
            }

            return p;
        }, []);

        this.neighbours.sort((a, b) => dist(a) - dist(b));
    };
}

function prepareChunk(group, idx) {
    return {
        voxels: new K3DVoxelsMap(group),
        size: [group.voxels.shape[2], group.voxels.shape[1], group.voxels.shape[0]],
        offset: group.coord.data,
        multiple: group.multiple,
        // one given inline has no id: negative, apart from those of chunks_ids
        id: group.id || -(idx + 1),
        idx,
    };
}

// the chunks among `ids` the browser holds: one it never got is left out, not the whole group
function knownChunks(K3D, ids) {
    const { chunkList } = K3D.getWorld();

    return ids.filter((id) => {
        if (!chunkList[id]) {
            console.warn(`K3D: a voxels group names chunk ${id}, which is not among the plot's voxel_chunks`);
        }

        return Boolean(chunkList[id]);
    });
}

function meshesOf(obj) {
    return new Map(obj.children.filter((g) => g.voxel).map((g) => [g.voxel.chunk.id, g]));
}

// takes chunks out and puts chunks in by id; the neighbours of both see it across their borders
function exchangeChunks(K3D, obj, removed, wanted) {
    const meshes = meshesOf(obj);
    const affectedIds = new Set();

    removed.forEach((id) => {
        const mesh = meshes.get(id);

        mesh.voxel.chunk.voxels.neighbours.forEach((value) => {
            affectedIds.add(value.id);
        });

        obj.remove(mesh);

        if (obj.outlineBatches) {
            obj.outlineBatches.remove(mesh);
        }

        obj.voxelsChunks = obj.voxelsChunks.filter((v) => v.id !== id);

        mesh.children.forEach(({ geometry, material }) => {
            geometry.dispose();
            material.dispose();
        });
        meshes.delete(id);
    });

    const added = knownChunks(K3D, wanted);

    added.forEach((id) => {
        const chunk = prepareChunk(K3D.getWorld().chunkList[id].attributes, obj.voxelsChunks.length);

        obj.voxelsChunks.push(chunk);
        meshes.set(id, obj.addChunk(chunk));
    });

    obj.voxelsChunks.forEach((chunk) => {
        chunk.voxels.setNeighbours(obj.voxelsChunks, chunk);
    });

    added.forEach((id) => {
        const { chunk } = meshes.get(id).voxel;

        affectedIds.add(chunk.id);
        chunk.voxels.neighbours.forEach((value) => {
            affectedIds.add(value.id);
        });
    });

    affectedIds.forEach((id) => {
        if (meshes.has(id)) {
            obj.updateChunk(meshes.get(id).voxel.chunk, true);
        }
    });

    // the box of the scene is asked for before the next frame places the new meshes
    obj.updateMatrixWorld(true);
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
        const chunkList = [];

        if (typeof (config.voxels_group) !== 'undefined') {
            config.voxels_group.forEach((group, idx) => {
                chunkList.push(prepareChunk(group, idx));
            });
        }

        if (typeof (config.chunks_ids) !== 'undefined') {
            knownChunks(K3D, config.chunks_ids).forEach((chunkId, idx) => {
                chunkList.push(prepareChunk(K3D.getWorld().chunkList[chunkId].attributes, idx));
            });
        }

        chunkList.forEach((chunk) => {
            chunk.voxels.setNeighbours(chunkList, chunk);
        });

        return VoxelsHelper.create(
            config,
            chunkList,
            config.space_size.data,
            K3D,
        ).then((obj) => {
            obj.replaceChunk = (id) => exchangeChunks(K3D, obj, [id], [id]);

            return obj;
        });
    },

    update(config, changes, obj, K3D) {
        return VoxelsHelper.update(config, changes, obj, K3D, (resolvedChanges) => {
            if (typeof (changes.chunks_ids) !== 'undefined' && !changes.chunks_ids.timeSeries) {
                const ids = Array.from(meshesOf(obj).keys()).filter((id) => id > 0);

                exchangeChunks(
                    K3D,
                    obj,
                    _.difference(ids, changes.chunks_ids),
                    _.difference(changes.chunks_ids, ids),
                );

                resolvedChanges.chunks_ids = null;
            }

            if (typeof (changes._hold_remeshing) !== 'undefined' && !changes._hold_remeshing.timeSeries) {
                obj.holdRemeshing = config._hold_remeshing;

                if (!config._hold_remeshing) {
                    obj.rebuildChunk();
                }

                resolvedChanges._hold_remeshing = null;
            }
        });
    },
};
