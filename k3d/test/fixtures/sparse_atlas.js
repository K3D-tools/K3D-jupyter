// node sparse_atlas.js <repo>/js : sampling the brick atlas must match sampling the dense array
const path = require('path');

const root = path.resolve(process.argv[2], 'src/core/lib/helpers');
const { createChunkedField } = require(path.join(root, 'chunkedField'));
const { buildAtlas, toHalf } = require(path.join(root, 'sparseAtlas'));
const Float16Array = require(path.join(root, 'float16Array'));

let seed = 4321;
const random = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;

    return seed / 4294967296;
};

function fromHalf(h) {
    const e = (h >> 10) & 31;
    const m = h & 1023;
    const s = h & 0x8000 ? -1 : 1;

    if (e === 0) {
        return s * m * 2 ** -24;
    }

    return e === 31 ? (m ? NaN : s * Infinity) : s * (1 + m / 1024) * 2 ** (e - 15);
}

// a texture read the way the GPU does it: texel centres at +0.5, edges clamped
function texture(data, size, decode, linear) {
    const at = (x, y, z) => decode(data[
        Math.min(Math.max(x, 0), size[0] - 1) + size[0] * (Math.min(Math.max(y, 0), size[1] - 1)
            + size[1] * Math.min(Math.max(z, 0), size[2] - 1))]);

    return (p) => {
        if (!linear) {
            return at(Math.floor(p[0]), Math.floor(p[1]), Math.floor(p[2]));
        }

        const b = p.map((v) => Math.floor(v - 0.5));
        const f = p.map((v, a) => v - 0.5 - b[a]);
        let sum = 0;

        for (let n = 0; n < 8; n++) {
            const d = [n & 1, (n >> 1) & 1, (n >> 2) & 1];

            sum += at(b[0] + d[0], b[1] + d[1], b[2] + d[2])
                * (d[0] ? f[0] : 1 - f[0]) * (d[1] ? f[1] : 1 - f[1]) * (d[2] ? f[2] : 1 - f[2]);
        }

        return sum;
    };
}

// what the shader does with a position in voxels of the whole space
function sparseSampler(atlas, field, decode, linear) {
    const read = texture(atlas.data, atlas.size, decode, linear);

    return (p) => {
        const v = p.map((x, a) => Math.min(Math.max(x, 0.5), field.size[a] - 0.5));
        const cell = v.map((x, a) => Math.min(Math.floor(x / field.chunkSize[a]), field.grid[a] - 1));
        const entry = field.keyOf(cell[0], cell[1], cell[2]) * 4;

        if (atlas.indirection[entry + 3] === 0) {
            return { value: atlas.empty, present: false };
        }

        return {
            value: read(v.map((x, a) => atlas.indirection[entry + a] * atlas.brick[a] + 1
                + x - cell[a] * field.chunkSize[a])),
            present: true,
        };
    };
}

function run(label, size, chunk, Type, opts) {
    const [W, H, L] = size;
    const grid = size.map((s, a) => Math.ceil(s / chunk[a]));
    const encode = Type === Float16Array ? toHalf : (v) => v;
    const decode = Type === Float16Array ? fromHalf : (v) => v;
    const empty = opts.empty;
    const dense = new Float64Array(W * H * L).fill(empty);
    const present = new Uint8Array(grid[0] * grid[1] * grid[2]);
    const chunks = [];

    for (let cz = 0; cz < grid[2]; cz++) {
        for (let cy = 0; cy < grid[1]; cy++) {
            for (let cx = 0; cx < grid[0]; cx++) {
                if (random() < opts.density) {
                    const data = new Type(chunk[0] * chunk[1] * chunk[2]);

                    present[cx + grid[0] * (cy + grid[1] * cz)] = 1;

                    for (let z = 0; z < chunk[2]; z++) {
                        for (let y = 0; y < chunk[1]; y++) {
                            for (let x = 0; x < chunk[0]; x++) {
                                const g = [cx * chunk[0] + x, cy * chunk[1] + y, cz * chunk[2] + z];
                                const hole = opts.holes && random() < 0.1;
                                const value = opts.integer ? Math.floor(random() * 200) : random() * 2 - 1;
                                const stored = hole ? (Type === Float16Array ? 0x7e00 : NaN) : encode(value);

                                data[x + chunk[0] * (y + chunk[1] * z)] = stored;

                                if (g[0] < W && g[1] < H && g[2] < L) {
                                    dense[g[0] + W * (g[1] + H * g[2])] = hole
                                        ? empty : decode(data[x + chunk[0] * (y + chunk[1] * z)]);
                                }
                            }
                        }
                    }

                    chunks.push({
                        data: { data, shape: [chunk[2], chunk[1], chunk[0]] },
                        coord: { data: new Uint32Array([cx * chunk[0], cy * chunk[1], cz * chunk[2]]) },
                    });
                }
            }
        }
    }

    const field = createChunkedField({ chunks, space_size: { data: new Uint32Array(size) }, fill_value: opts.fill || 0 });
    const atlas = buildAtlas(field, { maxSize: opts.maxSize || 2048, empty });
    let worst = 0;
    let checked = 0;
    let absent = 0;

    [true, false].forEach((linear) => {
        const reference = texture(dense, size, (v) => v, linear);
        const sparse = sparseSampler(atlas, field, decode, linear);

        for (let n = 0; n < 20000; n++) {
            // every tenth point sits right on a voxel or a chunk border
            const p = size.map((s) => (n % 10 === 0 ? Math.floor(random() * (s + 1)) : random() * s));
            const got = sparse(p);

            // next to a missing chunk a linear read stops half a voxel early: left out when chunks are missing
            const local = p.map((x, a) => x - Math.floor(x / chunk[a]) * chunk[a]);
            const inner = !opts.interior || !linear
                || local.every((x, a) => x >= 0.5 && x <= chunk[a] - 0.5);

            if (got.present && inner) {
                worst = Math.max(worst, Math.abs(got.value - reference(p)));
                checked += 1;
            } else if (got.present) {
                absent += 0;
            } else {
                absent += 1;

                if (got.value !== empty) {
                    worst = Infinity;
                }
            }
        }
    });

    const ok = worst < 1e-5 && checked > 1000 && atlas.size.every((s) => s <= (opts.maxSize || 2048));

    console.log(`${ok ? 'OK  ' : 'FAIL'} ${label}: ${chunks.length} chunks, atlas ${atlas.size.join('x')} `
        + `(${atlas.bricks.join('x')} bricks), ${checked} samples in chunks, ${absent} outside, worst error ${worst}`);

    if (!ok) {
        process.exitCode = 1;
    }
}

// every cell present: the sparse read is the dense read everywhere, borders included
run('all chunks, float32', [32, 24, 16], [8, 8, 8], Float32Array, { density: 1.1, empty: 0 });
run('all chunks, space not a multiple of the chunk', [30, 21, 13], [8, 8, 8], Float32Array, { density: 1.1, empty: 0 });
run('all chunks, uint8', [32, 24, 16], [8, 8, 8], Uint8Array, { density: 1.1, empty: 0, integer: true });
run('all chunks, float16', [32, 24, 16], [8, 8, 8], Float16Array, { density: 1.1, empty: 0 });
run('all chunks, NaN reads as empty', [32, 24, 16], [8, 8, 8], Float32Array, { density: 1.1, empty: -3, holes: true });
run('all chunks, float16 NaN reads as empty', [24, 24, 16], [8, 8, 8], Float16Array, { density: 1.1, empty: -3, holes: true });
run('non-cubic chunks, atlas squeezed along x', [32, 24, 16], [16, 8, 4], Float32Array, { density: 1.1, empty: 0, maxSize: 40 });
run('non-cubic chunks', [32, 24, 16], [16, 8, 4], Float32Array, { density: 1.1, empty: 0 });

// some chunks missing: what is read inside a chunk away from a missing neighbour is still exact
run('half of the chunks, nearest and linear', [32, 24, 16], [8, 8, 8], Float32Array, { density: 0.5, empty: 0, interior: true });

try {
    run('too many chunks', [64, 32, 32], [8, 8, 8], Float32Array, { density: 1.1, empty: 0, maxSize: 20 });
    console.log('FAIL an atlas past the texture limit was built');
    process.exitCode = 1;
} catch (error) {
    console.log(`OK   an atlas past the texture limit is refused: ${error.message}`);
}

// halves that have to round-trip exactly
[0, 1, -1, 0.5, -2.5, 65504, 1e-5, -3].forEach((v) => {
    if (Math.abs(fromHalf(toHalf(v)) - v) > Math.abs(v) * 1e-3 + 1e-7) {
        console.log(`FAIL toHalf(${v}) -> ${fromHalf(toHalf(v))}`);
        process.exitCode = 1;
    }
});
