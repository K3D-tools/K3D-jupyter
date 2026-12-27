// Marching cubes on a WebGPU backend: the CPU kernel's positions, in its order, read back to the CPU.
const THREE = require('three');
const { wgslTagFn } = require('three-mesh-bvh/webgpu');
const { edgeTable, triangleTable } = require('../../../core/lib/helpers/marchingCubesLookupTables');
const { isWebGPU } = require('./gpu');

const {
    storage, globalId, uniform, texture3D,
} = THREE.TSL;

// rows per workgroup
const GROUP = 64;
// how long the field stays on the card after a run, for a moved level to find it there
const HOLD_MS = 10000;
let held = null;

// vertices a cell of each of the 256 cases gives
const vertexCounts = new Uint32Array(256);

for (let index = 0; index < 256; index++) {
    while (triangleTable[index * 16 + vertexCounts[index]] !== -1) {
        vertexCounts[index] += 1;
    }
}

// the least float32 not below the value: a float32 is under one exactly when it is under the other
function leastFloat32NotBelow(value) {
    const float = new Float32Array([value]);

    if (float[0] >= value) {
        return float[0];
    }

    const bits = new Uint32Array(float.buffer);

    bits[0] += float[0] >= 0 ? 1 : -1;

    return float[0];
}

// where every grid line is, summed in float64 as the CPU kernel sums it, and every cell's size
function axis(steps, lines) {
    const at = new Float32Array(lines);
    let sum = 0;

    for (let k = 0; k < lines - 1; k++) {
        sum += steps[k];
        at[k + 1] = sum;
    }

    return at;
}

function createVolume(data, width, height, length) {
    const volume = new THREE.Data3DTexture(data, width, height, length);

    volume.format = THREE.RedFormat;
    volume.type = THREE.FloatType;
    volume.minFilter = THREE.NearestFilter;
    volume.magFilter = THREE.NearestFilter;
    volume.generateMipmaps = false;
    volume.unpackAlignment = 1;
    volume.needsUpdate = true;

    return volume;
}

// the field as a texture, the one of the previous run when it is the same array
function acquireVolume(data, width, height, length) {
    if (held !== null && held.data === data && held.width === width && held.height === height
        && held.length === length) {
        clearTimeout(held.timer);
    } else {
        if (held !== null) {
            clearTimeout(held.timer);

            // a run still reading it frees it when done: it is no longer the held one by then
            if (held.users === 0) {
                held.volume.dispose();
            }
        }

        held = {
            data, width, height, length, volume: createVolume(data, width, height, length), users: 0, timer: null,
        };
    }

    held.users += 1;

    return held;
}

function releaseVolume(entry, failed) {
    entry.users -= 1;

    // what a failed run uploaded may not be there at all
    if (failed && entry === held) {
        clearTimeout(entry.timer);
        held = null;
    }

    if (entry.users > 0) {
        return;
    }

    if (entry !== held) {
        entry.volume.dispose();

        return;
    }

    entry.timer = setTimeout(() => {
        if (held === entry && entry.users === 0) {
            entry.volume.dispose();
            held = null;
        }
    }, HOLD_MS);
}

function named(node, name) {
    // a fixed name keeps the WGSL of two runs identical, so the second reuses the pipeline
    node.setName(name);

    return node;
}

function table(array, type, name) {
    return named(storage(new THREE.StorageBufferAttribute(array, 1), type, array.length).toReadOnly(), name);
}

// a piece of a tagged template: its text and the nodes the text refers to
const part = (tokens, ...args) => ({ tokens: Array.from(tokens), args });

// one WGSL function out of pieces; a tagged template cannot take another one as an argument
function glue(pieces) {
    const tokens = [''];
    const args = [];

    pieces.forEach((piece) => {
        tokens[tokens.length - 1] += piece.tokens[0];
        piece.args.forEach((arg, i) => {
            args.push(arg);
            tokens.push(piece.tokens[i + 1]);
        });
    });

    return wgslTagFn(tokens, ...args);
}

// the walk both passes share: `cell` runs for every cell the surface crosses
function walk(params, before, cell, after) {
    return glue([
        part/* wgsl */`
            fn compute( globalId: vec3u ) -> void {

                let dims = vec3u( ${params.dims} );
                let rowsY = dims.y - 1u;
                let row = globalId.x;

                if ( row >= rowsY * ( dims.z - 1u ) ) {

                    return;

                }

                let j = i32( row % rowsY );
                let i = i32( row / rowsY );
                let cellsX = i32( dims.x ) - 1;
                let cut = ${params.cut};

                // the four corners a cell shares with the next one along x are read once
                var f0 = textureLoad( ${params.volume}, vec3i( 0, j, i ), 0 ).x;
                var f3 = textureLoad( ${params.volume}, vec3i( 0, j, i + 1 ), 0 ).x;
                var f4 = textureLoad( ${params.volume}, vec3i( 0, j + 1, i ), 0 ).x;
                var f7 = textureLoad( ${params.volume}, vec3i( 0, j + 1, i + 1 ), 0 ).x;
        `,
        before,
        part/* wgsl */`
                for ( var k = 0; k < cellsX; k ++ ) {

                    let f1 = textureLoad( ${params.volume}, vec3i( k + 1, j, i ), 0 ).x;
                    let f2 = textureLoad( ${params.volume}, vec3i( k + 1, j, i + 1 ), 0 ).x;
                    let f5 = textureLoad( ${params.volume}, vec3i( k + 1, j + 1, i ), 0 ).x;
                    let f6 = textureLoad( ${params.volume}, vec3i( k + 1, j + 1, i + 1 ), 0 ).x;
                    let index = u32( f0 < cut ) | ( u32( f1 < cut ) << 1u ) | ( u32( f2 < cut ) << 2u )
                        | ( u32( f3 < cut ) << 3u ) | ( u32( f4 < cut ) << 4u ) | ( u32( f5 < cut ) << 5u )
                        | ( u32( f6 < cut ) << 6u ) | ( u32( f7 < cut ) << 7u );
                    let n = ${params.vertexCounts}[ index ];

                    if ( n != 0u ) {
        `,
        cell,
        part/* wgsl */`
                    }

                    f0 = f1;
                    f3 = f2;
                    f4 = f5;
                    f7 = f6;

                }
        `,
        after,
        part/* wgsl */`
            }
        `,
    ]);
}

function countKernel(params) {
    return walk(
        params,
        part/* wgsl */`
                var total = 0u;
        `,
        part/* wgsl */`
                        total += n;
        `,
        part/* wgsl */`
                ${params.counts}[ row ] = total;
        `,
    );
}

// an edge's vertex: where the level falls between its two corners, the CPU kernel's expression
function edgeVertex(bit, edge, x, y, z) {
    return `if ( ( bits & ${bit}u ) != 0u ) { e[ ${edge} ] = vec3f( ${x}, ${y}, ${z} ); }`;
}

// isoLow is what float32 dropped of the level: it matters when a corner is within a rounding of it
const between = (from, step, a, b) => `${from} + ( ${step} * ( ( iso - ${a} ) + isoLow ) ) / ( ${b} - ${a} )`;

function emitKernel(params) {
    const edges = [
        edgeVertex(1, 0, between('x0', 'sx', 'f0', 'f1'), 'y0', 'z0'),
        edgeVertex(2, 1, 'x1', 'y0', between('z0', 'sz', 'f1', 'f2')),
        edgeVertex(4, 2, between('x0', 'sx', 'f3', 'f2'), 'y0', 'z1'),
        edgeVertex(8, 3, 'x0', 'y0', between('z0', 'sz', 'f0', 'f3')),
        edgeVertex(16, 4, between('x0', 'sx', 'f4', 'f5'), 'y1', 'z0'),
        edgeVertex(32, 5, 'x1', 'y1', between('z0', 'sz', 'f5', 'f6')),
        edgeVertex(64, 6, between('x0', 'sx', 'f7', 'f6'), 'y1', 'z1'),
        edgeVertex(128, 7, 'x0', 'y1', between('z0', 'sz', 'f4', 'f7')),
        edgeVertex(256, 8, 'x0', between('y0', 'sy', 'f0', 'f4'), 'z0'),
        edgeVertex(512, 9, 'x1', between('y0', 'sy', 'f1', 'f5'), 'z0'),
        edgeVertex(1024, 10, 'x1', between('y0', 'sy', 'f2', 'f6'), 'z1'),
        edgeVertex(2048, 11, 'x0', between('y0', 'sy', 'f3', 'f7'), 'z1'),
    ].join('\n');

    return walk(
        params,
        part/* wgsl */`
                // grid lines along x, y and z, then cell sizes along x, y and z
                let linesY = dims.x;
                let linesZ = linesY + dims.y;
                let stepsX = linesZ + dims.z;
                let stepsY = stepsX + dims.x - 1u;
                let stepsZ = stepsY + dims.y - 1u;
                let iso = ${params.level};
                let isoLow = ${params.levelLow};
                let y0 = ${params.grid}[ linesY + u32( j ) ];
                let y1 = ${params.grid}[ linesY + u32( j ) + 1u ];
                let sy = ${params.grid}[ stepsY + u32( j ) ];
                let z0 = ${params.grid}[ linesZ + u32( i ) ];
                let z1 = ${params.grid}[ linesZ + u32( i ) + 1u ];
                let sz = ${params.grid}[ stepsZ + u32( i ) ];
                var o = ${params.offsets}[ row ];
                let end = ${params.offsets}[ row + 1u ];
        `,
        part/* wgsl */`
                        // never past the row's own place, whatever the two passes made of a NaN
                        if ( o + n > end ) {

                            break;

                        }

                        let bits = ${params.edges}[ index ];
                        let x0 = ${params.grid}[ u32( k ) ];
                        let x1 = ${params.grid}[ u32( k ) + 1u ];
                        let sx = ${params.grid}[ stepsX + u32( k ) ];
                        var e: array<vec3f, 12>;

                        ${edges}

                        for ( var t = 0u; t < n; t ++ ) {

                            let point = e[ ${params.triangles}[ index * 16u + t ] ];
                            let slot = ( o + t ) * 3u;

                            ${params.positions}[ slot ] = point.x;
                            ${params.positions}[ slot + 1u ] = point.y;
                            ${params.positions}[ slot + 2u ] = point.z;

                        }

                        o += n;
        `,
        part``,
    );
}

// errors the device raises while `work` runs become a rejection, not zeros read as an empty mesh
function guarded(renderer, work) {
    const { device } = renderer.backend;
    const scopes = ['validation', 'out-of-memory', 'internal'];
    let result;
    let errors;

    scopes.forEach((scope) => device.pushErrorScope(scope));

    try {
        result = work();
    } finally {
        errors = scopes.map(() => device.popErrorScope());
    }

    return Promise.all(errors).then((raised) => {
        const error = raised.find((one) => one !== null);

        if (error) {
            throw new Error(error.message);
        }

        return result;
    });
}

function run(renderer, build, params, rows) {
    const kernel = build(params)(params).context({}).computeKernel([GROUP, 1, 1]);

    renderer.compute(kernel, [Math.ceil(rows / GROUP)]);

    return kernel;
}

module.exports = {
    /**
     * Whether this field can be polygonised on this renderer's GPU
     * @param {Object} renderer the plot's renderer, initialised
     * @param {Object} field as polygonise() takes it
     * @returns {Boolean}
     */
    supports(renderer, field) {
        const {
            data, width, height, length, level,
        } = field;

        if (!isWebGPU(renderer) || !renderer.backend.device || !(data instanceof Float32Array)
            || !Number.isFinite(level)) {
            return false;
        }

        const { limits } = renderer.backend.device;
        const rows = (height - 1) * (length - 1);

        return width > 1 && height > 1 && length > 1
            && Math.max(width, height, length) <= limits.maxTextureDimension3D
            && Math.ceil(rows / GROUP) <= limits.maxComputeWorkgroupsPerDimension
            // a GPU may take denormals, and differences of values this small, for zero
            && data.some((value) => Math.abs(value) > 1e-30);
    },

    /**
     * Polygonise a dense field: the positions of the CPU kernel, in its order
     * @param {Object} renderer the plot's renderer, initialised, on a WebGPU backend
     * @param {Object} field { data, width, height, length, level, stepsX, stepsY, stepsZ }
     * @returns {Promise<Float32Array>} three floats per vertex; rejects when the mesh does not
     * fit a buffer of this device
     */
    polygonise(renderer, field) {
        const {
            data, width, height, length, level, stepsX, stepsY, stepsZ,
        } = field;
        const rows = (height - 1) * (length - 1);
        const source = acquireVolume(data, width, height, length);
        const grid = new Float32Array(2 * (width + height + length) - 3);
        const counts = new THREE.StorageBufferAttribute(rows, 1, Uint32Array);
        const offsets = new THREE.StorageBufferAttribute(rows + 1, 1, Uint32Array);
        const tables = [];
        const kernels = [];
        let positions = null;

        grid.set(axis(stepsX, width), 0);
        grid.set(axis(stepsY, height), width);
        grid.set(axis(stepsZ, length), width + height);
        grid.set(stepsX.subarray(0, width - 1), width + height + length);
        grid.set(stepsY.subarray(0, height - 1), 2 * width + height + length - 1);
        grid.set(stepsZ.subarray(0, length - 1), 2 * (width + height) + length - 2);

        const shared = {
            globalId,
            volume: texture3D(source.volume),
            dims: uniform(new THREE.Vector3(width, height, length)),
            cut: uniform(leastFloat32NotBelow(level)),
            vertexCounts: table(vertexCounts, 'uint', 'k3dMarchVertexCounts'),
        };

        tables.push(shared.vertexCounts);

        function release(failed) {
            releaseVolume(source, failed);
            counts.dispose();
            offsets.dispose();
            tables.forEach((node) => node.value.dispose());
            kernels.forEach((kernel) => kernel.dispose());

            if (positions !== null) {
                positions.dispose();
            }
        }

        // inside the chain, so that a throw from the first dispatch is released like any other
        return Promise.resolve().then(() => guarded(renderer, () => {
            kernels.push(run(renderer, countKernel, {
                ...shared,
                counts: named(storage(counts, 'uint', rows), 'k3dMarchCounts'),
            }, rows));

            return renderer.getArrayBufferAsync(counts);
        })).then((buffer) => {
            const counted = new Uint32Array(buffer, 0, rows);
            let total = 0;

            for (let row = 0; row < rows; row++) {
                offsets.array[row] = total;
                total += counted[row];
            }

            offsets.array[rows] = total;

            if (total === 0) {
                return new Float32Array(0);
            }

            const { limits } = renderer.backend.device;

            if (total * 12 > Math.min(limits.maxStorageBufferBindingSize, limits.maxBufferSize)
                || total > 0x55555555) {
                throw new Error(`a mesh of ${total} vertices does not fit a buffer of this device`);
            }

            positions = new THREE.StorageBufferAttribute(total * 3, 1);

            const emit = {
                ...shared,
                level: uniform(Math.fround(level)),
                levelLow: uniform(level - Math.fround(level)),
                grid: table(grid, 'float', 'k3dMarchGrid'),
                edges: table(new Uint32Array(edgeTable), 'uint', 'k3dMarchEdges'),
                triangles: table(new Uint32Array(triangleTable), 'uint', 'k3dMarchTriangles'),
                offsets: named(storage(offsets, 'uint', rows + 1).toReadOnly(), 'k3dMarchOffsets'),
                positions: named(storage(positions, 'float', total * 3), 'k3dMarchPositions'),
            };

            tables.push(emit.grid, emit.edges, emit.triangles);

            return guarded(renderer, () => {
                kernels.push(run(renderer, emitKernel, emit, rows));

                return renderer.getArrayBufferAsync(positions);
            }).then((result) => new Float32Array(result, 0, total * 3));
        }).then((result) => {
            release(false);

            return result;
        }, (failure) => {
            release(true);
            throw failure;
        });
    },
};
