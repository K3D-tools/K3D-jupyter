const Float16Array = require('./float16Array');
const { decodeFloat16 } = require('./math');

const f32 = new Float32Array(1);
const u32 = new Uint32Array(f32.buffer);

function toHalf(value) {
    f32[0] = value;

    const bits = u32[0];
    const sign = (bits >>> 16) & 0x8000;
    const exponent = ((bits >>> 23) & 0xff) - 112;
    const mantissa = bits & 0x7fffff;

    if (exponent <= 0) {
        return exponent < -10 ? sign : sign + (((mantissa | 0x800000) >> (1 - exponent)) + 0x1000 >> 13);
    }

    if (exponent >= 31) {
        return sign | 0x7c00;
    }

    return sign + (exponent << 10) + ((mantissa + 0x1000) >> 13);
}

/**
 * How a typed array of voxels stores a value and marks a hole (a NaN).
 * @param {Function} Type the constructor of the chunks' data
 * @param {Number} value
 */
function storage(Type, value) {
    if (Type === Float16Array) {
        // half-float bits in a Uint16Array: NaN is an exponent of all ones over any mantissa
        return { value: toHalf(value), isHole: (v) => (v & 0x7c00) === 0x7c00 && (v & 0x3ff) !== 0 };
    }

    if (Type === Float32Array || Type === Float64Array) {
        return { value, isHole: undefined };
    }

    return { value, isHole: null };
}

/**
 * The lowest value a typed array of voxels stores: what a hole becomes when it must never win.
 */
function lowest(Type) {
    if (Type === Float16Array) {
        return -65504;
    }

    return Type === Float32Array || Type === Float64Array ? -3.0e38 : 0;
}

function hasHole(field) {
    const { isHole } = storage(Float16Array, 0);

    return Array.from(field.chunks.values()).some((chunk) => chunk.data.some((v) => isHole(v)));
}

/**
 * Bricks along each axis of a 3D texture holding `count` bricks, as near a cube as fits.
 */
function layout(count, brick, maxSize) {
    const most = brick.map((b) => Math.min(255, Math.floor(maxSize / b)));
    const ax = Math.max(1, Math.min(most[0], Math.ceil(Math.cbrt(count))));
    const ay = Math.max(1, Math.min(most[1], Math.ceil(Math.sqrt(count / ax))));
    const az = Math.max(1, Math.ceil(count / (ax * ay)));

    if (az > most[2]) {
        throw new Error(`K3D: ${count} chunks of ${brick.map((b) => b - 2).join('x')} voxels do not fit `
            + `a 3D texture of ${maxSize} per axis`);
    }

    return [ax, ay, az];
}

/**
 * The chunks of a field packed into one 3D texture: each a brick with one voxel of its
 * neighbours around it, so filtering never reads another brick. `indirection` says, per cell of
 * the chunk grid, which brick holds it (x, y, z in bricks; 255 in the fourth byte when there is one).
 * @memberof K3D.Helpers
 * @param {Object} field from createChunkedField
 * @param {Object} options maxSize of a 3D texture axis; empty, the value read where no chunk is
 * (the field's fill value when left out); hole, what a NaN becomes: 'lowest' or nothing for empty
 * @return {Object}
 */
function buildAtlas(field, options) {
    const maxSize = (options && options.maxSize) || 2048;
    const first = field.chunks.values().next().value;
    let Type = first ? first.data.constructor : Float32Array;

    field.chunks.forEach((chunk) => {
        // chunks of several kinds have only float32 in common
        if (chunk.data.constructor !== Type) {
            Type = Float32Array;
        }
    });

    // the lowest half-float is within reach of real data once filtered with it: holes that must
    // read as no data need the range of float32
    if (Type === Float16Array && options && options.hole === 'lowest' && hasHole(field)) {
        Type = Float32Array;
        field.chunks.forEach((chunk) => {
            chunk.data = Float32Array.from(chunk.data, (v) => decodeFloat16(v));
        });
    }

    const empty = options && Number.isFinite(options.empty) ? options.empty : field.fill;
    const stored = storage(Type, empty);
    const hole = options && options.hole === 'lowest' ? lowest(Type) : empty;
    const storedHole = storage(Type, hole).value;
    const brick = field.chunkSize.map((s) => s + 2);
    const bricks = layout(field.chunks.size, brick, maxSize);
    const size = [bricks[0] * brick[0], bricks[1] * brick[1], bricks[2] * brick[2]];
    const data = new Type(size[0] * size[1] * size[2]);
    const scratch = new Type(brick[0] * brick[1] * brick[2]);
    const indirection = new Uint8Array(field.grid[0] * field.grid[1] * field.grid[2] * 4);
    let slot = 0;

    data.fill(stored.value);

    field.chunks.forEach((chunk) => {
        const sx = slot % bricks[0];
        const sy = Math.floor(slot / bricks[0]) % bricks[1];
        const sz = Math.floor(slot / (bricks[0] * bricks[1]));
        const at = field.keyOf(chunk.ix, chunk.iy, chunk.iz) * 4;

        field.block(chunk.ix, chunk.iy, chunk.iz, 1, 1, scratch, stored.value, stored.isHole, storedHole);

        for (let z = 0; z < brick[2]; z++) {
            for (let y = 0; y < brick[1]; y++) {
                const from = brick[0] * (y + brick[1] * z);

                data.set(
                    scratch.subarray(from, from + brick[0]),
                    sx * brick[0] + size[0] * ((sy * brick[1] + y) + size[1] * (sz * brick[2] + z)),
                );
            }
        }

        indirection[at] = sx;
        indirection[at + 1] = sy;
        indirection[at + 2] = sz;
        indirection[at + 3] = 255;
        slot += 1;
    });

    return {
        data,
        size,
        brick,
        bricks,
        indirection,
        grid: field.grid,
        empty,
        hole,
    };
}

module.exports = {
    buildAtlas,
    layout,
    lowest,
    storage,
    toHalf,
};
