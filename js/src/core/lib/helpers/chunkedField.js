/**
 * A scalar field kept as chunks of a larger, mostly empty space. Whatever no chunk covers,
 * and every NaN inside one, reads as the fill value.
 * @memberof K3D.Helpers
 */

function plain(value) {
    return value && typeof (value.data) !== 'undefined' ? value.data : value;
}

function isChunked(config) {
    return Boolean(config.chunks && config.chunks.length > 0
        && config.space_size && plain(config.space_size).length === 3);
}

/**
 * @param {Object} config an object's json: chunks [{data: {data, shape: [z, y, x]},
 * coord: [x, y, z] in voxels}], space_size [x, y, z], fill_value
 * @return {Object}
 */
function createChunkedField(config) {
    const size = Array.from(plain(config.space_size));
    const fill = Number.isFinite(config.fill_value) ? config.fill_value : 0;
    const chunkSize = [1, 1, 1];

    config.chunks.forEach((chunk) => {
        // a chunk at the far edge of the space may come trimmed: the grid is the largest one's
        chunkSize[0] = Math.max(chunkSize[0], chunk.data.shape[2]);
        chunkSize[1] = Math.max(chunkSize[1], chunk.data.shape[1]);
        chunkSize[2] = Math.max(chunkSize[2], chunk.data.shape[0]);
    });

    const grid = size.map((s, axis) => Math.max(1, Math.ceil(s / chunkSize[axis])));
    const chunks = new Map();

    const keyOf = (ix, iy, iz) => ix + grid[0] * (iy + grid[1] * iz);
    const inGrid = (ix, iy, iz) => ix >= 0 && iy >= 0 && iz >= 0
        && ix < grid[0] && iy < grid[1] && iz < grid[2];

    function set(chunk) {
        const coord = plain(chunk.coord);
        const ix = Math.floor(coord[0] / chunkSize[0]);
        const iy = Math.floor(coord[1] / chunkSize[1]);
        const iz = Math.floor(coord[2] / chunkSize[2]);

        if (!inGrid(ix, iy, iz)) {
            return null;
        }

        const entry = {
            ix,
            iy,
            iz,
            data: chunk.data.data,
            shape: [chunk.data.shape[2], chunk.data.shape[1], chunk.data.shape[0]],
        };

        chunks.set(keyOf(ix, iy, iz), entry);

        return entry;
    }

    config.chunks.forEach(set);

    /**
     * The voxels of one chunk with `lo` more before it and `hi` more after it on every axis,
     * written into `out` (x fastest): what a consumer needs to work on a chunk alone.
     * `empty` is what is read where no chunk is, in the units of `out`; `isHole` tells a stored
     * value that means no data (NaN when left out, nothing when null) and `hole` replaces it
     * (`empty` when left out).
     */
    function block(ix, iy, iz, lo, hi, out, empty, isHole, hole) {
        const nx = chunkSize[0] + lo + hi;
        const ny = chunkSize[1] + lo + hi;
        const nz = chunkSize[2] + lo + hi;
        // the block's first voxel, in the space
        const x0 = ix * chunkSize[0] - lo;
        const y0 = iy * chunkSize[1] - lo;
        const z0 = iz * chunkSize[2] - lo;
        let touched = false;

        empty = typeof (empty) === 'undefined' ? fill : empty;
        hole = typeof (hole) === 'undefined' ? empty : hole;
        out.fill(empty, 0, nx * ny * nz);

        for (let cz = iz - (lo > 0 ? 1 : 0); cz <= iz + (hi > 0 ? 1 : 0); cz++) {
            for (let cy = iy - (lo > 0 ? 1 : 0); cy <= iy + (hi > 0 ? 1 : 0); cy++) {
                for (let cx = ix - (lo > 0 ? 1 : 0); cx <= ix + (hi > 0 ? 1 : 0); cx++) {
                    const chunk = inGrid(cx, cy, cz) ? chunks.get(keyOf(cx, cy, cz)) : undefined;

                    if (chunk) {
                        // the chunk's first voxel in the space, and the overlap with the block
                        const ox = cx * chunkSize[0];
                        const oy = cy * chunkSize[1];
                        const oz = cz * chunkSize[2];
                        const xa = Math.max(x0, ox);
                        const xb = Math.min(x0 + nx, ox + chunk.shape[0]);
                        const ya = Math.max(y0, oy);
                        const yb = Math.min(y0 + ny, oy + chunk.shape[1]);
                        const za = Math.max(z0, oz);
                        const zb = Math.min(z0 + nz, oz + chunk.shape[2]);

                        if (xa < xb && ya < yb && za < zb) {
                            touched = true;

                            for (let z = za; z < zb; z++) {
                                for (let y = ya; y < yb; y++) {
                                    const from = (xa - ox) + chunk.shape[0]
                                        * ((y - oy) + chunk.shape[1] * (z - oz));

                                    out.set(
                                        chunk.data.subarray(from, from + (xb - xa)),
                                        (xa - x0) + nx * ((y - y0) + ny * (z - z0)),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }

        if (touched && typeof (isHole) === 'undefined') {
            for (let i = nx * ny * nz - 1; i >= 0; i--) {
                // eslint-disable-next-line no-self-compare
                if (out[i] !== out[i]) {
                    out[i] = hole;
                }
            }
        } else if (touched && isHole) {
            for (let i = nx * ny * nz - 1; i >= 0; i--) {
                if (isHole(out[i])) {
                    out[i] = hole;
                }
            }
        }

        return touched;
    }

    /**
     * Grid cells a consumer reading `hi` voxels past a chunk has to visit: the chunks themselves
     * and the empty cells right before one.
     */
    function cells(hi) {
        const found = new Map();
        const back = hi > 0 ? 1 : 0;

        chunks.forEach((chunk) => {
            for (let dz = 0; dz <= back; dz++) {
                for (let dy = 0; dy <= back; dy++) {
                    for (let dx = 0; dx <= back; dx++) {
                        const ix = chunk.ix - dx;
                        const iy = chunk.iy - dy;
                        const iz = chunk.iz - dz;

                        if (inGrid(ix, iy, iz)) {
                            found.set(keyOf(ix, iy, iz), [ix, iy, iz]);
                        }
                    }
                }
            }
        });

        return Array.from(found.values());
    }

    /**
     * The stored value of one voxel, undefined where no chunk is.
     */
    function at(x, y, z) {
        const ix = Math.floor(x / chunkSize[0]);
        const iy = Math.floor(y / chunkSize[1]);
        const iz = Math.floor(z / chunkSize[2]);
        const chunk = inGrid(ix, iy, iz) ? chunks.get(keyOf(ix, iy, iz)) : undefined;
        const lx = x - ix * chunkSize[0];
        const ly = y - iy * chunkSize[1];
        const lz = z - iz * chunkSize[2];

        if (!chunk || lx >= chunk.shape[0] || ly >= chunk.shape[1] || lz >= chunk.shape[2]) {
            return undefined;
        }

        return chunk.data[lx + chunk.shape[0] * (ly + chunk.shape[1] * lz)];
    }

    return {
        size,
        chunkSize,
        grid,
        fill,
        chunks,
        keyOf,
        set,
        block,
        cells,
        at,
    };
}

/**
 * [z, y, x] of the voxel grid of a volumetric object's json, whichever way the volume arrived.
 */
function volumeShape(config) {
    if (isChunked(config)) {
        const size = plain(config.space_size);

        return [size[2], size[1], size[0]];
    }

    // every keyframe of a series lies on the same grid
    const volume = config.volume.timeSeries
        ? config.volume[Object.keys(config.volume).find((key) => !Number.isNaN(parseFloat(key)))] : config.volume;

    return Array.isArray(volume) ? volume[0].shape : volume.shape;
}

module.exports = {
    isChunked,
    createChunkedField,
    volumeShape,
};
