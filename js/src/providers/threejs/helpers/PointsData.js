// What a cloud of points is made of, the same for the billboards and for the instanced spheres,
// for create() and for update().
const THREE = require('three');
const colorMapHelper = require('../../../core/lib/helpers/colorMap');
const interactionsHelper = require('./Interactions');
const pointsCallback = require('../interactions/PointsCallback');
const pointsIntersect = require('../interactions/PointsIntersect');
const { uniform } = require('./nodes');
const Fn = require('./Fn');

const { TSL } = THREE;
const COLORMAP_KEYS = ['color_map', 'opacity_function'];
const DATA_KEYS = [
    'positions', 'point_size', 'point_sizes', 'color', 'colors', 'attribute', 'color_range', 'opacities',
    ...COLORMAP_KEYS,
];

// `known` are positions read before, when they are not what changed
function readPoints(config, known = null) {
    const positions = known || new Float32Array(Fn.given(config.positions) || 0);
    const count = Math.floor(positions.length / 3);
    const colorMap = Fn.given(config.color_map);
    const colorRange = Fn.given(config.color_range);
    const attribute = colorMap && colorRange ? Fn.perItem(config, 'attribute', count, 'points') : null;
    const opacities = Fn.perItem(config, 'opacities', count, 'points');
    let opacityFunction = Fn.given(config.opacity_function);

    if (attribute && opacityFunction === null) {
        opacityFunction = [colorMap[0], 1.0, colorMap[colorMap.length - 4], 1.0];
    }

    return {
        count,
        positions,
        attribute,
        colorMap,
        colorRange,
        opacityFunction,
        opacities,
        colors: attribute ? null : Fn.perItem(config, 'colors', count, 'points'),
        color: new THREE.Color(config.color),
        size: config.point_size,
        sizes: Fn.perItem(config, 'point_sizes', count, 'points'),
        // the function is [value, alpha, value, alpha, ...]
        hasAlpha: opacities !== null
            || (attribute !== null && opacityFunction.some((value, i) => i % 2 === 1 && value < 1.0)),
    };
}

// what the buffers and the shader were built for; another layout is a rebuild
function layoutOf(points) {
    return [points.count, Boolean(points.attribute), Boolean(points.opacities), Boolean(points.sizes)].join();
}

// the base colour multiplies the colours, or stands for them
function vertexColors(points) {
    return points.colors ? Fn.tintedColors(points.colors, points.color)
        : Fn.getColorsArray(points.color, points.count);
}

function gradient(points) {
    return colorMapHelper.createCanvasGradient(points.colorMap, 1024, 1, points.opacityFunction);
}

// not DynamicDrawUsage: three uploads such a buffer every frame, changed or not
function setInstanced(geometry, name, values, itemSize) {
    const attribute = geometry.attributes[name];

    if (attribute) {
        attribute.array.set(values);
        attribute.needsUpdate = true;
    } else {
        geometry.setAttribute(name, new THREE.InstancedBufferAttribute(new Float32Array(values), itemSize));
    }
}

/**
 * The per point buffers of the colour, whichever the points are coloured by.
 */
function setColoring(geometry, points) {
    if (points.attribute) {
        setInstanced(geometry, 'attributes', points.attribute, 1);
    } else {
        setInstanced(geometry, 'color', vertexColors(points), 3);
    }

    if (points.opacities) {
        setInstanced(geometry, 'opacities', points.opacities, 1);
    }
}

/**
 * Uniforms of the colormap, null when the points are not coloured by an attribute.
 */
function colorMapUniforms(points) {
    if (!points.attribute) {
        return null;
    }

    const colormap = new THREE.CanvasTexture(
        gradient(points),
        THREE.UVMapping,
        THREE.ClampToEdgeWrapping,
        THREE.ClampToEdgeWrapping,
        THREE.NearestFilter,
        THREE.NearestFilter,
    );
    colormap.needsUpdate = true;

    return {
        low: uniform(points.colorRange[0]),
        high: uniform(points.colorRange[1]),
        colormap: TSL.texture(colormap),
    };
}

function setBlending(material, opacity, points) {
    material.depthWrite = opacity === 1.0 && !points.hasAlpha;
    material.transparent = opacity !== 1.0 || points.hasAlpha;
}

/**
 * Bounds of the cloud, grown by the radius of the largest point when that is a length in the world.
 */
function setBounds(geometry, points, inPixels) {
    const cloud = new THREE.BufferGeometry();
    const largest = points.sizes ? points.sizes.reduce((a, b) => (b > a ? b : a), 0.0) : points.size;

    cloud.setAttribute('position', new THREE.BufferAttribute(points.positions, 3));
    Fn.computeFiniteBounds(cloud);

    if (!cloud.boundingBox.isEmpty()) {
        Fn.expandBoundingBox(cloud.boundingBox, inPixels ? 0.0 : largest * 0.5);
    }

    geometry.boundingBox = cloud.boundingBox;

    return cloud.boundingSphere;
}

/**
 * Picking, armed with the positions of the moment it is switched on.
 */
function preparePicking(config, object, K3D) {
    function start() {
        const { positions, count } = object.k3dPoints;
        const cloud = new THREE.BufferGeometry();
        const drawn = [];

        for (let i = 0; i < count; i++) {
            if (Number.isFinite(positions[i * 3] + positions[i * 3 + 1] + positions[i * 3 + 2])) {
                drawn.push(i, i, i);
            }
        }

        if (object.interactions || drawn.length === 0) {
            return;
        }

        cloud.setAttribute('position', new THREE.BufferAttribute(positions, 3));

        const geometry = pointsIntersect.prepareGeometry(cloud);

        if (drawn.length < count * 3) {
            geometry.setIndex(drawn);
        }

        interactionsHelper.init(
            { click_callback: true },
            object,
            K3D,
            pointsCallback,
            geometry,
            pointsIntersect.Intersect,
        );
        // init's own is bound to these positions
        object.startInteraction = start;
    }

    object.startInteraction = start;
    object.stopInteraction = () => {};

    if (config.click_callback || config.hover_callback) {
        start();
    }
}

/**
 * The update() both kinds of points share.
 * @param {Function} applyShape (obj, points, keys) writes positions and sizes its own way
 */
function updatePoints(config, changes, obj, K3D, applyShape) {
    const resolvedChanges = {};
    const keys = DATA_KEYS.filter((key) => Fn.hasChanged(changes, key));

    if (keys.length > 0) {
        const now = Fn.currentConfig(config, changes);

        if (!Fn.isResolved(now, DATA_KEYS)) {
            return false;
        }

        const changed = (...names) => names.some((name) => keys.includes(name));
        const points = readPoints(now, changed('positions') ? null : obj.k3dPoints.positions);
        const { uniforms } = obj.material;

        if (layoutOf(points) !== layoutOf(obj.k3dPoints)) {
            return false;
        }

        obj.k3dPoints = points;

        if (changed('positions', 'point_size', 'point_sizes')) {
            applyShape(obj, points, keys);
        }

        if (changed('color', 'colors', 'attribute', 'opacities')) {
            setColoring(obj.geometry, points);
        }

        if (points.attribute) {
            [uniforms.low.value, uniforms.high.value] = points.colorRange;
            // the colours carry it already, the colormap is multiplied by it
            (uniforms.k3dTint ? uniforms.k3dTint.value : obj.material.color).copy(points.color);

            if (changed(...COLORMAP_KEYS)) {
                uniforms.colormap.value.image = gradient(points);
                uniforms.colormap.value.needsUpdate = true;
            }
        }

        if (changed('positions') && obj.interactions) {
            obj.stopInteraction();
            obj.startInteraction();
        }

        keys.forEach((key) => {
            resolvedChanges[key] = null;
        });
    }

    interactionsHelper.update(config, changes, resolvedChanges, obj);

    Fn.commonUpdate(config, changes, resolvedChanges, obj, K3D);

    if (K3D.parameters.depthPeels === 0) {
        const { transparent } = obj.material;

        setBlending(obj.material, obj.material.opacity, obj.k3dPoints);

        if (obj.material.transparent !== transparent) {
            obj.material.needsUpdate = true;
        }
    }

    if (Fn.areAllChangesResolve(changes, resolvedChanges)) {
        return Promise.resolve({ json: config, obj });
    }

    return false;
}

module.exports = {
    readPoints,
    setInstanced,
    setColoring,
    colorMapUniforms,
    setBlending,
    setBounds,
    preparePicking,
    updatePoints,
};
