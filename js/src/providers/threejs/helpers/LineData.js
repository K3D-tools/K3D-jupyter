// What a line is made of, the same for every shader, for create() and update(), and for the
// cinematic proxy: which vertices are joined, where they are and how they are coloured.
const THREE = require('three');
const { mergeGeometries } = require('three/examples/jsm/utils/BufferGeometryUtils');
const { colorsToFloat32Array } = require('../../../core/lib/helpers/buffer');
const streamLine = require('./Streamline');
const Fn = require('./Fn');

const COLORING_KEYS = ['color', 'colors', 'attribute', 'color_range', 'color_map'];

/**
 * The edges of a lines object as pairs of vertex numbers, every undirected edge once.
 * @return {Uint32Array}
 */
function uniqueEdges(config) {
    const vertices = config.vertices.data;
    const indices = Fn.guardIndices(config.indices.data, vertices, 'lines');
    const jump = config.indices_type === 'segment' ? 2 : 3;
    const vertexCount = Math.floor(vertices.length / 3);
    const seen = new Set();
    const edges = [];

    function addEdge(a, b) {
        const key = Math.min(a, b) * vertexCount + Math.max(a, b);

        if (!seen.has(key)) {
            seen.add(key);
            edges.push(a, b);
        }
    }

    for (let i = 0; i + jump <= indices.length; i += jump) {
        addEdge(indices[i], indices[i + 1]);

        if (jump === 3) {
            addEdge(indices[i + 1], indices[i + 2]);
            addEdge(indices[i + 2], indices[i]);
        }
    }

    return new Uint32Array(edges);
}

// per vertex values in the order they are drawn: as given, or repeated for every edge
function inDrawOrder(values, itemSize, edges) {
    if (edges === null) {
        return new Float32Array(values);
    }

    const result = new Float32Array(edges.length * itemSize);

    for (let i = 0; i < edges.length; i++) {
        for (let c = 0; c < itemSize; c++) {
            result[i * itemSize + c] = values[edges[i] * itemSize + c];
        }
    }

    return result;
}

/**
 * Either colors, or an attribute with the map and the range to read it through.
 */
function lineColoring(config, vertexCount, what) {
    const colorMap = Fn.given(config.color_map);
    const colorRange = Fn.given(config.color_range);
    const attribute = colorMap && colorRange ? Fn.perItem(config, 'attribute', vertexCount, what) : null;

    if (attribute) {
        return {
            attribute, colorMap, colorRange, colors: null,
        };
    }

    const colors = Fn.perItem(config, 'colors', vertexCount, what);

    return {
        attribute: null,
        colors: colors ? colorsToFloat32Array(colors)
            : Fn.getColorsArray(new THREE.Color(config.color !== undefined ? config.color : 0xff00), vertexCount),
    };
}

/**
 * The buffers of a flat line: uvs or colors, whichever it is coloured by.
 */
function lineBuffers(config, edges, what) {
    const vertices = config.vertices.data;
    const {
        attribute, colorRange, colorMap, colors,
    } = lineColoring(config, vertices.length / 3, what);

    return {
        positions: inDrawOrder(vertices, 3, edges),
        colors: attribute ? null : inDrawOrder(colors, 3, edges),
        uvs: attribute ? inDrawOrder(attribute, 1, edges)
            .map((value) => Fn.scaleToColorRange(value, colorRange[0], colorRange[1])) : null,
        colorMap: attribute ? colorMap : null,
    };
}

/**
 * Buffers for the keys update() can apply to `obj`; null when it has to be rebuilt.
 */
function changedLineBuffers(config, changes, obj, what) {
    const now = Fn.currentConfig(config, changes);
    const vertices = Fn.given(now.vertices);

    if (!Fn.isResolved(now, COLORING_KEYS) || !vertices || vertices.length !== obj.k3dLine.verticesLength) {
        return null;
    }

    const buffers = lineBuffers(now, obj.k3dLine.edges, what);

    return Boolean(buffers.uvs) === obj.k3dLine.colorMapped ? buffers : null;
}

/**
 * A tube along the line, or one per edge. Coloured by its uv when an attribute is mapped.
 */
function tubeGeometry(config, edges, radius, radialSegments, what) {
    const vertices = config.vertices.data;
    const { attribute, colorRange, colors } = lineColoring(config, Math.floor(vertices.length / 3), what);

    if (edges === null) {
        return streamLine(vertices, attribute, radius, radialSegments, null, colors, colorRange);
    }

    const tubes = [];

    for (let e = 0; e < edges.length; e += 2) {
        const edge = edges.subarray(e, e + 2);

        tubes.push(streamLine(
            inDrawOrder(vertices, 3, edge),
            attribute ? [attribute[edge[0]], attribute[edge[1]]] : null,
            radius,
            radialSegments,
            null,
            attribute ? null : inDrawOrder(colors, 3, edge),
            colorRange,
        ));
    }

    // no edges: the empty tube carries the same attributes
    return tubes.length > 0 ? mergeGeometries(tubes)
        : streamLine([], attribute, radius, radialSegments, null, colors, colorRange);
}

module.exports = {
    COLORING_KEYS,
    uniqueEdges,
    lineBuffers,
    changedLineBuffers,
    tubeGeometry,
};
