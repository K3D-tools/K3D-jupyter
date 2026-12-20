const { edgeTable, triangleTable } = require('./marchingCubesLookupTables');

// where the surface cuts each of the twelve edges of the cell at hand
const vertexList = new Float32Array(12 * 3);

/**
 * Polygonise one layer of marching cubes: the cells between slices i and i + 1 of the field
 * @method marchingCubesPolygonise
 * @memberof K3D.Helpers
 * @param {Object} out triangles so far, { data: Float32Array, length: Number }; data grows as needed
 * @param {TypedArray} field scalar field R^3
 * @param {Number} iso isolation threshold
 * @param {Number} width number of elements along x
 * @param {Number} height number of elements along y
 * @param {Number} i index of the layer
 * @param {Number} z z coordinate of the layer
 * @param {TypedArray} stepsX size of every cell along x
 * @param {TypedArray} stepsY size of every cell along y
 * @param {Number} sz size of the layer along z
 * @param {Number} x0 x coordinate of the first cell
 * @param {Number} y0 y coordinate of the first row
 * @param {Number} cellsX cells to walk along x, all of them by default
 * @param {Number} cellsY rows to walk along y, all of them by default
 */
module.exports = function (
    out,
    field,
    iso,
    width,
    height,
    i,
    z,
    stepsX,
    stepsY,
    sz,
    x0 = 0,
    y0 = 0,
    cellsX = width - 1,
    cellsY = height - 1,
) {
    const slice = width * height;
    let { data } = out;
    let o = out.length;
    let y = y0;

    for (let j = 0; j < cellsY; j++) {
        const sy = stepsY[j];
        let ptr = i * slice + j * width;
        let x = x0;
        // the four corners a cell shares with the next one along x are read once
        let f0 = field[ptr];
        let f3 = field[ptr + slice];
        let f4 = field[ptr + width];
        let f7 = field[ptr + width + slice];

        for (let k = 0; k < cellsX; k++, ptr++) {
            const sx = stepsX[k];
            const f1 = field[ptr + 1];
            const f2 = field[ptr + slice + 1];
            const f5 = field[ptr + width + 1];
            const f6 = field[ptr + width + slice + 1];
            const index = (f0 < iso ? 1 : 0) | (f1 < iso ? 2 : 0) | (f2 < iso ? 4 : 0) | (f3 < iso ? 8 : 0)
                | (f4 < iso ? 16 : 0) | (f5 < iso ? 32 : 0) | (f6 < iso ? 64 : 0) | (f7 < iso ? 128 : 0);
            const bits = edgeTable[index];

            if (bits !== 0) {
                if (bits & 1) {
                    vertexList[0] = x + (sx * (iso - f0)) / (f1 - f0);
                    vertexList[1] = y;
                    vertexList[2] = z;
                }

                if (bits & 2) {
                    vertexList[3] = x + sx;
                    vertexList[4] = y;
                    vertexList[5] = z + (sz * (iso - f1)) / (f2 - f1);
                }

                if (bits & 4) {
                    vertexList[6] = x + (sx * (iso - f3)) / (f2 - f3);
                    vertexList[7] = y;
                    vertexList[8] = z + sz;
                }

                if (bits & 8) {
                    vertexList[9] = x;
                    vertexList[10] = y;
                    vertexList[11] = z + (sz * (iso - f0)) / (f3 - f0);
                }

                if (bits & 16) {
                    vertexList[12] = x + (sx * (iso - f4)) / (f5 - f4);
                    vertexList[13] = y + sy;
                    vertexList[14] = z;
                }

                if (bits & 32) {
                    vertexList[15] = x + sx;
                    vertexList[16] = y + sy;
                    vertexList[17] = z + (sz * (iso - f5)) / (f6 - f5);
                }

                if (bits & 64) {
                    vertexList[18] = x + (sx * (iso - f7)) / (f6 - f7);
                    vertexList[19] = y + sy;
                    vertexList[20] = z + sz;
                }

                if (bits & 128) {
                    vertexList[21] = x;
                    vertexList[22] = y + sy;
                    vertexList[23] = z + (sz * (iso - f4)) / (f7 - f4);
                }

                if (bits & 256) {
                    vertexList[24] = x;
                    vertexList[25] = y + (sy * (iso - f0)) / (f4 - f0);
                    vertexList[26] = z;
                }

                if (bits & 512) {
                    vertexList[27] = x + sx;
                    vertexList[28] = y + (sy * (iso - f1)) / (f5 - f1);
                    vertexList[29] = z;
                }

                if (bits & 1024) {
                    vertexList[30] = x + sx;
                    vertexList[31] = y + (sy * (iso - f2)) / (f6 - f2);
                    vertexList[32] = z + sz;
                }

                if (bits & 2048) {
                    vertexList[33] = x;
                    vertexList[34] = y + (sy * (iso - f3)) / (f7 - f3);
                    vertexList[35] = z + sz;
                }

                // a cell gives five triangles at most
                if (o + 45 > data.length) {
                    const grown = new Float32Array(Math.max(data.length * 2, 1024));

                    grown.set(data.subarray(0, o));
                    data = grown;
                }

                for (let t = index << 4; triangleTable[t] !== -1; t++) {
                    const e = triangleTable[t] * 3;

                    data[o++] = vertexList[e];
                    data[o++] = vertexList[e + 1];
                    data[o++] = vertexList[e + 2];
                }
            }

            x += sx;
            f0 = f1;
            f3 = f2;
            f4 = f5;
            f7 = f6;
        }

        y += sy;
    }

    out.data = data;
    out.length = o;
};
