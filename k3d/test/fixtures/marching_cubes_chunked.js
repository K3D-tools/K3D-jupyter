// node marching_cubes_chunked.js <repo>/js : the chunked walk must give the triangles of the dense one
const path = require('path');

const root = path.resolve(process.argv[2], 'src/core/lib/helpers');
const polygonise = require(path.join(root, 'marchingCubesPolygonise'));
const { createChunkedField, isChunked } = require(path.join(root, 'chunkedField'));
const { polygoniseCell, scratchFor, concat } = require(path.join(root, 'marchingCubesChunked'));

function dense(field, level, width, height, length) {
    const mesh = { data: new Float32Array(1 << 16), length: 0 };
    const steps = (count) => new Float64Array(count).fill(1.0 / count);
    const stepsX = steps(width - 1);
    const stepsY = steps(height - 1);
    const stepsZ = steps(length - 1);
    let z = 0;

    for (let i = 0; i < length - 1; i++) {
        polygonise(mesh, field, level, width, height, i, z, stepsX, stepsY, stepsZ[i]);
        z += stepsZ[i];
    }

    return mesh.data.slice(0, mesh.length);
}

function triangles(positions) {
    const out = [];

    for (let i = 0; i < positions.length; i += 9) {
        // the chunked walk sums coordinates the way the dense one does, so the bits must match
        out.push(Array.from(new Uint32Array(positions.buffer, positions.byteOffset + i * 4, 9)).join(','));
    }

    return out.sort();
}

let seed = 12345;
const random = () => {
    seed = (seed * 1664525 + 1013904223) >>> 0;

    return seed / 4294967296;
};

function run(label, size, chunk, fill, level, make, Type, trim) {
    const [W, H, L] = size;
    const full = new Float32Array(W * H * L).fill(fill);
    const chunks = [];
    const grid = size.map((s, a) => Math.ceil(s / chunk[a]));

    for (let cz = 0; cz < grid[2]; cz++) {
        for (let cy = 0; cy < grid[1]; cy++) {
            for (let cx = 0; cx < grid[0]; cx++) {
                if (random() < 0.45) {
                    // edge chunks either come whole (voxels past the space are ignored) or trimmed
                    const sx = trim ? Math.min(chunk[0], W - cx * chunk[0]) : chunk[0];
                    const sy = trim ? Math.min(chunk[1], H - cy * chunk[1]) : chunk[1];
                    const sz = trim ? Math.min(chunk[2], L - cz * chunk[2]) : chunk[2];
                    const data = new Type(sx * sy * sz);

                    for (let z = 0; z < sz; z++) {
                        for (let y = 0; y < sy; y++) {
                            for (let x = 0; x < sx; x++) {
                                const gx = cx * chunk[0] + x;
                                const gy = cy * chunk[1] + y;
                                const gz = cz * chunk[2] + z;
                                const value = make(gx, gy, gz);

                                data[x + sx * (y + sy * z)] = value;

                                if (gx < W && gy < H && gz < L) {
                                    // eslint-disable-next-line no-self-compare
                                    full[gx + W * (gy + H * gz)] = value !== value ? fill : data[x + sx * (y + sy * z)];
                                }
                            }
                        }
                    }

                    chunks.push({
                        data: { data, shape: [sz, sy, sx] },
                        coord: { data: new Uint32Array([cx * chunk[0], cy * chunk[1], cz * chunk[2]]) },
                    });
                }
            }
        }
    }

    const config = { chunks, space_size: { data: new Uint32Array(size) }, fill_value: fill };
    const field = createChunkedField(config);
    const scratch = scratchFor(field);
    const parts = [];
    const cells = field.cells(1);

    cells.forEach((cell) => {
        const part = polygoniseCell(field, cell, level, scratch);

        if (part) {
            parts.push(part);
        }
    });

    const a = triangles(dense(full, level, W, H, L));
    const b = triangles(concat(parts));
    const same = a.length === b.length && a.every((t, i) => t === b[i]);

    console.log(`${same ? 'OK  ' : 'FAIL'} ${label}: chunked ${isChunked(config)}, ${chunks.length} of `
        + `${grid[0] * grid[1] * grid[2]} chunks, cells visited ${cells.length}, cells with surface ${parts.length}, `
        + `triangles dense ${a.length} / chunked ${b.length}`);

    if (!same) {
        process.exitCode = 1;
    }
}

const blob = (x, y, z) => Math.sin(x * 0.31) + Math.cos(y * 0.27) + Math.sin(z * 0.23 + x * 0.05);

run('float field, whole edge chunks', [40, 37, 29], [16, 16, 16], 0, 0.4, blob, Float32Array, false);
run('float field, trimmed edge chunks', [40, 37, 29], [16, 16, 16], 0, 0.4, blob, Float32Array, true);
run('fill above the level', [33, 33, 33], [16, 16, 16], 2, 0.4, blob, Float32Array, false);
run('binary mask uint8', [50, 34, 41], [8, 8, 8], 0, 0.5, (x, y, z) => (blob(x, y, z) > 0.6 ? 1 : 0), Uint8Array, false);
run('non-cubic chunks', [45, 30, 26], [16, 8, 4], 0, 0.1, blob, Float32Array, true);
run('NaN reads as fill', [36, 36, 36], [16, 16, 16], 0, 0.4,
    (x, y, z) => ((x + y + z) % 7 === 0 ? NaN : blob(x, y, z)), Float32Array, false);
run('one chunk is the space', [16, 16, 16], [16, 16, 16], 0, 0.4, blob, Float32Array, false);
