const marchingCubesPolygonise = require('./marchingCubesPolygonise');

// triangles of the cell at hand, reused from one cell to the next
const mesh = { data: new Float32Array(1 << 12), length: 0 };
const grids = new WeakMap();

// voxel coordinates summed step by step, the way the dense walk sums them: the same bits
function axis(count) {
    const cells = Math.max(count - 1, 1);
    const steps = new Float64Array(cells).fill(1.0 / cells);
    const at = new Float64Array(cells + 1);

    for (let n = 0; n < cells; n++) {
        at[n + 1] = at[n] + steps[n];
    }

    return { steps, at };
}

function gridOf(field) {
    if (!grids.has(field)) {
        grids.set(field, [axis(field.size[0]), axis(field.size[1]), axis(field.size[2])]);
    }

    return grids.get(field);
}

/**
 * Marching cubes over one cell of a chunked field: the same triangles the dense walk gives for
 * these voxels, in the dense walk's coordinates (0..1 between the first and the last voxel).
 * @memberof K3D.Helpers
 * @param {Object} field from createChunkedField
 * @param {Array} cell [ix, iy, iz] in the chunk grid
 * @param {Number} level
 * @param {Float32Array} scratch at least (chunkSize + 1)^3 long
 * @return {Float32Array|null} triangle positions, null when the surface misses the cell
 */
function polygoniseCell(field, cell, level, scratch) {
    const [ix, iy, iz] = cell;
    const width = field.chunkSize[0] + 1;
    const height = field.chunkSize[1] + 1;
    const length = field.chunkSize[2] + 1;

    if (!field.block(ix, iy, iz, 0, 1, scratch)) {
        return null;
    }

    let below = false;
    let above = false;

    for (let i = width * height * length - 1; i >= 0; i--) {
        if (scratch[i] < level) {
            below = true;
        } else {
            above = true;
        }
    }

    if (!(below && above)) {
        return null;
    }

    const x0 = ix * field.chunkSize[0];
    const y0 = iy * field.chunkSize[1];
    const z0 = iz * field.chunkSize[2];
    // a cube needs the voxel after it, and the space ends at its last voxel
    const nx = Math.min(field.chunkSize[0], field.size[0] - 1 - x0);
    const ny = Math.min(field.chunkSize[1], field.size[1] - 1 - y0);
    const nz = Math.min(field.chunkSize[2], field.size[2] - 1 - z0);
    const [gridX, gridY, gridZ] = gridOf(field);

    mesh.length = 0;

    for (let i = 0; i < nz; i++) {
        marchingCubesPolygonise(
            mesh,
            scratch,
            level,
            width,
            height,
            i,
            gridZ.at[z0 + i],
            gridX.steps,
            gridY.steps,
            gridZ.steps[z0 + i],
            gridX.at[x0],
            gridY.at[y0],
            nx,
            ny,
        );
    }

    return mesh.length > 0 ? mesh.data.slice(0, mesh.length) : null;
}

function scratchFor(field) {
    return new Float32Array(
        (field.chunkSize[0] + 1) * (field.chunkSize[1] + 1) * (field.chunkSize[2] + 1),
    );
}

function concat(parts) {
    let total = 0;

    parts.forEach((part) => {
        total += part.length;
    });

    const merged = new Float32Array(total);
    let offset = 0;

    parts.forEach((part) => {
        merged.set(part, offset);
        offset += part.length;
    });

    return merged;
}

module.exports = {
    polygoniseCell,
    scratchFor,
    concat,
};
