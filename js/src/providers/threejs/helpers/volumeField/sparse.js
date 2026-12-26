const THREE = require('three');
const { volumeTexture } = require('../Fn');
const { buildAtlas } = require('../../../../core/lib/helpers/sparseAtlas');

const { TSL } = THREE;

/**
 * A volume kept as the chunks that hold data: a brick atlas and, per cell of the chunk grid,
 * where its brick lies. Where no chunk is, the field reads `empty`.
 * @param {Object} field from createChunkedField
 * @param {Object} options linear: filter between voxels; maxSize: longest 3D texture axis;
 * empty: the value read where no chunk is (the field's fill value when left out);
 * hole: 'lowest' makes a NaN the lowest value the data type holds, else it reads as empty
 */
module.exports = function (field, options) {
    const built = buildAtlas(field, { maxSize: options.maxSize, empty: options.empty, hole: options.hole });
    const atlas = volumeTexture(built.data, [built.size[2], built.size[1], built.size[0]], options.linear);
    const indirection = new THREE.Data3DTexture(built.indirection, built.grid[0], built.grid[1], built.grid[2]);

    indirection.format = THREE.RGBAFormat;
    indirection.type = THREE.UnsignedByteType;
    indirection.generateMipmaps = false;
    indirection.minFilter = THREE.NearestFilter;
    indirection.magFilter = THREE.NearestFilter;
    indirection.wrapS = THREE.ClampToEdgeWrapping;
    indirection.wrapT = THREE.ClampToEdgeWrapping;
    indirection.wrapR = THREE.ClampToEdgeWrapping;
    indirection.needsUpdate = true;

    const atlasNode = TSL.texture3D(atlas);
    const indirectionNode = TSL.texture3D(indirection);
    const size = TSL.vec3(field.size[0], field.size[1], field.size[2]);
    const chunk = TSL.vec3(field.chunkSize[0], field.chunkSize[1], field.chunkSize[2]);
    const grid = TSL.vec3(built.grid[0], built.grid[1], built.grid[2]);
    const brick = TSL.vec3(built.brick[0], built.brick[1], built.brick[2]);
    const atlasSize = TSL.vec3(built.size[0], built.size[1], built.size[2]);
    // an 8-bit texture is read normalised; the field reads in the units of the data
    const scale = atlas.type === THREE.UnsignedByteType ? 255.0 : 1.0;
    const empty = TSL.float(built.empty);

    // the brick of the cell a position falls in: xyz in bricks, w above 0.5 when there is one
    const entryAt = (voxel, cell) => indirectionNode.sample(cell.add(0.5).div(grid)).level(0);

    const sample = TSL.Fn(([coord]) => {
        // clamped half a voxel in, as a dense texture clamps to its edge
        const voxel = TSL.clamp(coord.mul(size), TSL.vec3(0.5), size.sub(0.5)).toVar();
        const cell = TSL.min(TSL.floor(voxel.div(chunk)), grid.sub(1.0)).toVar();
        const entry = entryAt(voxel, cell).toVar();
        const slot = TSL.floor(entry.xyz.mul(255.0).add(0.5));
        const texel = slot.mul(brick).add(1.0).add(voxel.sub(cell.mul(chunk)));
        const value = atlasNode.sample(texel.div(atlasSize)).level(0).mul(scale);

        return TSL.mix(TSL.vec4(empty, empty, empty, 1.0), value, TSL.step(0.5, entry.w));
    });

    return {
        sparse: true,
        // what a march needs to walk the chunk grid: sizes in voxels, cells, and a cell on [0, 1]^3
        nodes: {
            size,
            grid,
            cellSize: chunk.div(size),
            empty,
        },
        // the longest walk through the grid, in cells
        maxCells: built.grid[0] + built.grid[1] + built.grid[2] + 3,
        // above 0.5 where the cell holds a chunk
        occupied(cell) {
            return indirectionNode.sample(cell.add(0.5).div(grid)).level(0).w;
        },
        shape: [field.size[2], field.size[1], field.size[0]],
        size: new THREE.Vector3(field.size[0], field.size[1], field.size[2]),
        texture: atlas,
        indirection,
        field,
        atlas: built,
        sample(coord) {
            return sample(coord);
        },
        dispose() {
            atlas.dispose();
            indirection.dispose();
        },
    };
};
