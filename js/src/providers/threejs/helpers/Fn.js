const THREE = require('three');
const { createCanvasGradient } = require('../../../core/lib/helpers/colorMap');
const Float16Array = require('../../../core/lib/helpers/float16Array');
const { filterableScalarData } = require('./nodes');

function scaleToColorRange(value, low, high) {
    const range = high - low;

    return range !== 0 ? (value - low) / range : 0.5;
}

function getSpaceDimensionsFromTargetElement(world) {
    // A zero here means the host has not laid the node out yet (a flex row that derives width
    // from content, a collapsed Accordion, a hidden Tab), never that there is nothing to draw.
    // Passing it on gives a 0 aspect, a 0-sized canvas and 0-sized peel targets, and the node
    // then stays zero forever, so the ResizeObserver has no change to react to. Falling back to
    // the intrinsic size of a canvas keeps the pipeline valid and gives the node a width, and
    // the observer applies the real size as soon as the layout resolves.
    return [
        world.targetDOMNode.offsetWidth || 300,
        world.targetDOMNode.offsetHeight || 150,
    ];
}

function nonEmpty(value) {
    return Boolean(value && value.data && value.data.length > 0);
}

function getSide(config) {
    const map = {
        front: THREE.FrontSide, back: THREE.BackSide, double: THREE.DoubleSide,
    };

    if (config.opacity < 1.0) {
        return map.double;
    }

    if (!config.side) {
        return map.front;
    }

    return map[config.side] || map.front;
}

// what a zero scale becomes, against the largest axis: too small to see, still invertible
const COLLAPSED_AXIS = 1e-6;

/**
 * Matrix4 of a row-major model_matrix; nothing given is the identity. A zero scale stays
 * invertible, because three reads a singular matrix back as "no scale at all".
 */
function modelMatrix(field) {
    const matrix = new THREE.Matrix4();
    const data = field && (field.data || field);

    if (!data || data.length !== 16) {
        return matrix;
    }

    matrix.set(...data);

    // not extractBasis: it answers a singular matrix with the identity's axes
    const axes = [0, 1, 2].map((i) => new THREE.Vector3().setFromMatrixColumn(matrix, i));
    const lengths = axes.map((axis) => axis.length());
    const kept = [0, 1, 2].filter((i) => lengths[i] !== 0);

    if (kept.length === 3) {
        return matrix;
    }

    const size = COLLAPSED_AXIS * (Math.max(...lengths) || 1.0);

    if (kept.length === 0) {
        axes[0].set(1, 0, 0);
    }

    if (kept.length < 2) {
        const i = kept.length === 0 ? 0 : kept[0];
        const smallest = ['x', 'y', 'z'].reduce((a, b) => (Math.abs(axes[i][b]) < Math.abs(axes[i][a]) ? b : a));

        axes[(i + 1) % 3][smallest] = 1.0;
        axes[(i + 1) % 3].cross(axes[i]);
    }

    [0, 1, 2].forEach((i) => {
        if (axes[i].lengthSq() === 0) {
            axes[i].crossVectors(axes[(i + 1) % 3], axes[(i + 2) % 3]);
        }

        if (lengths[i] === 0) {
            axes[i].normalize().multiplyScalar(size);
        }
    });

    const translation = new THREE.Vector3().setFromMatrixPosition(matrix);

    return matrix.makeBasis(axes[0], axes[1], axes[2]).setPosition(translation);
}

// position, quaternion and scale cannot hold a shear: the rest of the matrix is multiplied in here
function updateShearedMatrix() {
    this.matrix.compose(this.position, this.quaternion, this.scale).multiply(this.k3dShear);
    this.matrixWorldNeedsUpdate = true;
}

/**
 * Places an object: model_matrix times the offset the object was built with (initialPosition,
 * initialScale). The one way for create() and update() alike. position, quaternion and scale
 * stay live - the gizmo writes them - and a shear rides on top of them.
 */
function applyModelMatrix(object, field) {
    const matrix = modelMatrix(field).multiply(new THREE.Matrix4().compose(
        object.initialPosition || new THREE.Vector3(0, 0, 0),
        new THREE.Quaternion(),
        object.initialScale || new THREE.Vector3(1, 1, 1),
    ));

    // back to Object3D.prototype's
    delete object.updateMatrix;
    delete object.k3dShear;

    matrix.decompose(object.position, object.quaternion, object.scale);
    object.updateMatrix();

    const tolerance = 1e-5 * matrix.getMaxScaleOnAxis();
    // the volume shaders march a box of translation, rotation and scale alone
    const uniforms = object.material && object.material.uniforms;
    const rigid = Boolean(uniforms && uniforms.rotation && uniforms.translation);

    if (!rigid && matrix.elements.some((v, i) => Math.abs(v - object.matrix.elements[i]) > tolerance)) {
        object.quaternion.normalize();
        object.updateMatrix();
        object.k3dShear = object.matrix.clone().invert().multiply(matrix);
        object.updateMatrix = updateShearedMatrix;
        object.updateMatrix();
    }

    object.updateMatrixWorld();
}

/**
 * The values of an array trait, null when there are none: an empty array counts as not given.
 */
function given(field) {
    const data = field && (field.data || field);

    return data && data.length > 0 ? data : null;
}

/**
 * An array trait with one value per item. One of another length would make WebGPU drop the
 * whole frame, other objects included, so it is named and left out.
 */
function perItem(config, key, count, what) {
    const data = given(config[key]);

    if (data !== null && data.length !== count) {
        console.warn(`K3D.${what}: ${key} has ${data.length} values where ${count} are needed - drawing without it`);

        return null;
    }

    return data;
}

/**
 * Keeps an object with nothing in it - no points, no edges - out of the render. Drawing buffers
 * of zero length invalidates the frame on WebGPU, and with it every other object.
 */
function skipWhenEmpty(object) {
    const { index, attributes, instanceCount } = object.geometry;

    if (attributes.position.count === 0 || (index && index.count === 0)
        || instanceCount === 0 || object.count === 0) {
        object.layers.disableAll();
    }
}

/** Whether update() has a value for the trait, rather than the keyframes of a time series. */
function hasChanged(changes, key) {
    return typeof (changes[key]) !== 'undefined' && (changes[key] === null || !changes[key].timeSeries);
}

/** The json as it stands after `changes`: what create() would be given now. */
function currentConfig(config, changes) {
    const current = { ...config };

    Object.keys(changes).forEach((key) => {
        if (hasChanged(changes, key)) {
            current[key] = changes[key];
        }
    });

    return current;
}

/** Whether none of the traits is the raw keyframes of a time series. */
function isResolved(config, keys) {
    return keys.every((key) => !config[key] || !config[key].timeSeries);
}

/**
 * One object type drawn by several shaders. The object remembers the one that built it, so a
 * change of shader - alone, with other traits or in a time series - is always a rebuild.
 * @param {Object} shaders the strategy of each shader
 * @param {Function} nameOf the trait's value to a key of `shaders`
 * @param {Function} normalize fills in the defaults of a json
 */
function byShader(shaders, nameOf, normalize) {
    return {
        create(config, K3D) {
            normalize(config);

            const name = nameOf(config.shader);

            return shaders[name].create(config, K3D).then((object) => {
                object.k3dShader = name;

                return object;
            });
        },

        update(config, changes, obj, K3D) {
            const { shader, ...rest } = changes;

            if (shader !== undefined
                && (!hasChanged(changes, 'shader') || nameOf(shader) !== obj.k3dShader)) {
                return false;
            }

            return shaders[obj.k3dShader].update(config, rest, obj, K3D);
        },
    };
}

module.exports = {
    given,
    isResolved,
    byShader,
    perItem,
    skipWhenEmpty,
    hasChanged,
    currentConfig,
    modelMatrix,
    applyModelMatrix,
    scaleToColorRange,
    /**
     * Finds the nearest (greater than x) power of two of given x
     * @inner
     * @memberof K3D.Providers.ThreeJS.Objects.Text
     * @param {Number} x
     * @returns {Number}
     */
    closestPowOfTwo(x) {
        return 2 ** Math.ceil(Math.log(x) / Math.log(2));
    },

    /**
     * Get object By id
     * @param {K3D.Core} world
     * @param {String} id
     * @method getObjectById
     * @memberof K3D.Providers.ThreeJS.Helpers
     * @returns {Object}
     */
    getObjectById(world, id) {
        return world.ObjectsById[id];
    },

    /**
     * Get dimensions of the space in which we're going to draw
     * @param {K3D.Core~world} world
     * @method getSpaceDimensionsFromTargetElement
     * @memberof K3D.Providers.ThreeJS.Helpers
     * @returns {Array.<Number,Number>}
     */
    getSpaceDimensionsFromTargetElement,

    /**
     * Window resize listener
     * @param {K3D.Core~world} world
     * @method resizeListener
     * @memberof K3D.Providers.ThreeJS.Helpers
     */
    resizeListener(world) {
        const dimensions = getSpaceDimensionsFromTargetElement(world);

        world.width = dimensions[0];
        world.height = dimensions[1];

        world.camera.aspect = world.width / world.height;
        world.camera.updateProjectionMatrix();

        // the frustum decides which DOM labels are drawn; a new aspect leaves it stale
        this.recalculateFrustum(world.camera);

        world.renderer.setSize(world.width, world.height);
    },

    /**
     * getColorsArray
     * @memberof K3D.Providers.ThreeJS.Helpers
     * @param  {THREE.Color} color
     * @param  {Number} size
     * @return {Float32Array}
     */
    /**
     * Base colour of a json without one: white next to another colour source, as in Python.
     * @param {Object} config
     * @param {Array<String>} sources keys of the other colour sources
     * @param {Number} fallback the colour when none of them is given
     * @return {Number}
     */
    baseColor(config, sources, fallback) {
        return sources.some((key) => given(config[key]) !== null) ? 0xffffff : fallback;
    },

    /**
     * Packed colours as floats, multiplied by a base colour.
     * @param {Array} packed 0xRRGGBB per item
     * @param {THREE.Color} color
     * @return {Float32Array}
     */
    tintedColors(packed, color) {
        const colors = new Float32Array(packed.length * 3);

        for (let i = 0; i < packed.length; i++) {
            colors[i * 3] = (((packed[i] >> 16) & 255) / 255) * color.r;
            colors[i * 3 + 1] = (((packed[i] >> 8) & 255) / 255) * color.g;
            colors[i * 3 + 2] = ((packed[i] & 255) / 255) * color.b;
        }

        return colors;
    },

    getColorsArray(color, size) {
        const colors = new Float32Array(size * 3);
        let i;

        for (i = 0; i < colors.length; i += 3) {
            colors[i] = color.r;
            colors[i + 1] = color.g;
            colors[i + 2] = color.b;
        }

        return colors;
    },

    /**
     * getTwoColorsArray
     * @memberof K3D.Providers.ThreeJS.Helpers
     * @param  {THREE.Color} color1
     * @param  {THREE.Color} color2
     * @param  {Number} size
     * @return {Float32Array}
     */
    getTwoColorsArray(color1, color2, size) {
        const colors = new Float32Array(size * 3);
        let i;

        for (i = 0; i < colors.length; i += 6) {
            colors[i] = color1.r;
            colors[i + 1] = color1.g;
            colors[i + 2] = color1.b;

            colors[i + 3] = color2.r;
            colors[i + 4] = color2.g;
            colors[i + 5] = color2.b;
        }

        return colors;
    },

    /**
     * Increase dimensions of a bounding box by delta in all 6 directions
     * @memberof K3D.Providers.ThreeJS.Helpers
     * @param  {Box3} bbox
     * @param  {Number} delta
     */
    expandBoundingBox(bbox, delta) {
        bbox.min.x -= delta;
        bbox.max.x += delta;
        bbox.min.y -= delta;
        bbox.max.y += delta;
        bbox.min.z -= delta;
        bbox.max.z += delta;
    },

    /**
     * Compute geometry.boundingBox and geometry.boundingSphere skipping non-finite vertices.
     * NaN vertices are a supported way to break a line strip into separate segments, so they
     * must not poison the bounds (THREE's own compute* propagates NaN, and a NaN bounding box
     * ends up in the scene bounding box, giving NaN camera near/far planes).
     * @memberof K3D.Providers.ThreeJS.Helpers
     * @param  {THREE.BufferGeometry} geometry
     */
    computeFiniteBounds(geometry) {
        const positions = geometry.attributes.position.array;
        const box = new THREE.Box3();

        box.makeEmpty();

        for (let i = 0; i < positions.length; i += 3) {
            const x = positions[i];
            const y = positions[i + 1];
            const z = positions[i + 2];

            if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
                if (x < box.min.x) box.min.x = x;
                if (x > box.max.x) box.max.x = x;
                if (y < box.min.y) box.min.y = y;
                if (y > box.max.y) box.max.y = y;
                if (z < box.min.z) box.min.z = z;
                if (z > box.max.z) box.max.z = z;
            }
        }

        const sphere = new THREE.Sphere();

        if (box.isEmpty()) {
            sphere.makeEmpty();
        } else {
            box.getCenter(sphere.center);

            let maxRadiusSq = 0;

            for (let i = 0; i < positions.length; i += 3) {
                const x = positions[i];
                const y = positions[i + 1];
                const z = positions[i + 2];

                if (Number.isFinite(x) && Number.isFinite(y) && Number.isFinite(z)) {
                    const dx = x - sphere.center.x;
                    const dy = y - sphere.center.y;
                    const dz = z - sphere.center.z;
                    const radiusSq = dx * dx + dy * dy + dz * dz;

                    if (radiusSq > maxRadiusSq) {
                        maxRadiusSq = radiusSq;
                    }
                }
            }

            sphere.radius = Math.sqrt(maxRadiusSq);
        }

        geometry.boundingBox = box;
        geometry.boundingSphere = sphere;
    },

    /**
     * generateArrow
     * @memberof K3D.Providers.ThreeJS.Helpers
     * @param  {THREE.BufferGeometry} coneGeometry
     * @param  {Array} lineVertices
     * @param  {THREE.BufferGeometry} heads
     * @param  {THREE.Vector3d} origin
     * @param  {THREE.Vector3d} destination
     * @param  {THREE.Color} headColor
     * @param  {Number} headHeight
     */
    generateArrow(coneGeometry, lineVertices, heads, origin, destination, headColor, headHeight) {
        const axis = new THREE.Vector3();
        const direction = new THREE.Vector3().subVectors(destination, origin);
        const length = direction.length();
        const colors = [];
        let i;
        let quaternion = new THREE.Quaternion();
        let lineDestination;

        direction.normalize();

        // line
        lineVertices.push(origin.x, origin.y, origin.z);

        // head
        if (coneGeometry !== null) {
            coneGeometry = coneGeometry.clone();

            lineDestination = new THREE.Vector3().copy(origin).add(direction.clone()
                .multiplyScalar(length - headHeight));

            lineVertices.push(lineDestination.x, lineDestination.y, lineDestination.z);

            for (i = 0; i < coneGeometry.attributes.position.count; i++) {
                colors.push(headColor.r);
                colors.push(headColor.g);
                colors.push(headColor.b);
            }

            coneGeometry.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));

            if (direction.y > 0.99999) {
                quaternion.set(0, 0, 0, 1);
            } else if (direction.y < -0.99999) {
                quaternion.set(1, 0, 0, 0);
            } else {
                axis.set(direction.z, 0, -direction.x).normalize();
                quaternion = new THREE.Quaternion().setFromAxisAngle(axis, Math.acos(direction.y));
            }

            coneGeometry.applyMatrix4(new THREE.Matrix4().makeRotationFromQuaternion(quaternion));
            coneGeometry.translate(destination.x, destination.y, destination.z);

            if (!heads) {
                heads = [coneGeometry];
            } else {
                heads.push(coneGeometry);
            }
        } else {
            lineVertices.push(destination.x, destination.y, destination.z);
        }

        return heads;
    },

    handleColorMap(geometry, colorMap, colorRange, attributes, material, opacityFunction) {
        let uvs;
        let i;

        const canvas = createCanvasGradient(colorMap, 1024, 1, opacityFunction);

        const texture = new THREE.CanvasTexture(
            canvas,
            THREE.UVMapping,
            THREE.ClampToEdgeWrapping,
            THREE.ClampToEdgeWrapping,
            THREE.NearestFilter,
            THREE.NearestFilter,
        );
        texture.needsUpdate = true;

        material.setValues({
            map: texture, color: 0xffffff,
        });

        if (attributes) {
            uvs = new Float32Array(attributes.length);

            for (i = 0; i < attributes.length; i++) {
                uvs[i] = scaleToColorRange(attributes[i], colorRange[0], colorRange[1]);
            }

            geometry.setAttribute('uv', new THREE.BufferAttribute(uvs, 1));
        }
    },

    /**
     * Colour channels a volume carries per voxel, 0 when it is a scalar field to map.
     * @param {Array} shape [z, y, x] for a scalar field, [z, y, x, 3|4] for colour
     * @returns {Number}
     */
    volumeChannels(shape) {
        return (shape.length === 4 && (shape[3] === 3 || shape[3] === 4)) ? shape[3] : 1;
    },

    /**
     * Data3DTexture for one volume, scalar or colour.
     *
     * A colour volume is uploaded as RGBA even when it arrives as RGB: WebGL2 aligns texture
     * rows to 4 bytes, so RGB8 needs a width divisible by 4 and silently shears the image
     * otherwise. Padding once at load costs a third of the memory and works on every driver.
     * @returns {THREE.Data3DTexture}
     */
    volumeTexture(data, shape, interpolation) {
        const channels = module.exports.volumeChannels(shape);
        // WebGPU filters no integer format: Int16/Int32 arrive as float32, values unchanged
        let payload = filterableScalarData(data);

        if (channels === 3) {
            const voxels = shape[0] * shape[1] * shape[2];
            const source = payload;
            const opaque = (source instanceof Uint8Array) ? 255 : 1.0;

            payload = new source.constructor(voxels * 4);

            for (let i = 0, o = 0, s = 0; i < voxels; i++) {
                payload[o++] = source[s++];
                payload[o++] = source[s++];
                payload[o++] = source[s++];
                payload[o++] = opaque;
            }
        }

        const texture = new THREE.Data3DTexture(payload, shape[2], shape[1], shape[0]);

        texture.format = (channels > 1) ? THREE.RGBAFormat : THREE.RedFormat;
        texture.type = module.exports.typedArrayToThree(payload.constructor);
        texture.generateMipmaps = false;

        if (interpolation) {
            texture.minFilter = THREE.LinearFilter;
            texture.magFilter = THREE.LinearFilter;
        } else {
            texture.minFilter = THREE.NearestFilter;
            texture.magFilter = THREE.NearestFilter;
        }

        texture.wrapS = THREE.ClampToEdgeWrapping;
        texture.wrapT = THREE.ClampToEdgeWrapping;
        texture.wrapR = THREE.ClampToEdgeWrapping;
        texture.needsUpdate = true;

        return texture;
    },

    typedArrayToThree(creator) {
        if (creator === Uint8Array) {
            return THREE.UnsignedByteType;
        }

        if (creator === Int16Array) {
            return THREE.ShortType;
        }

        if (creator === Int32Array) {
            return THREE.IntType;
        }

        if (creator === Float16Array) {
            return THREE.HalfFloatType;
        }

        if (creator === Float32Array) {
            return THREE.FloatType;
        }

        return null;
    },

    areAllChangesResolve(changes, resolvedChanges) {
        // the headless diff seeds every change set with id/type - identity, not mutation
        return Object.keys(changes)
            .filter((key) => key !== 'id' && key !== 'type')
            .every((key) => typeof (resolvedChanges[key]) !== 'undefined');
    },

    // a trait's value after `changes`; null while it is a time series not resolved to a frame
    currentValue(config, changes, key) {
        const isFrame = (value) => typeof (value) !== 'undefined' && value !== null && !value.timeSeries;

        if (isFrame(changes[key])) {
            return changes[key];
        }

        return isFrame(config[key]) ? config[key] : null;
    },

    guardIndices(indices, vertices, what) {
        if (indices === null || vertices === null) {
            return indices;
        }

        const vertexCount = Math.floor(vertices.length / 3);

        for (let i = 0; i < indices.length; i++) {
            if (indices[i] >= vertexCount) {
                console.error(`K3D.${what}: index ${indices[i]} reaches beyond ${vertexCount} vertices - `
                    + 'drawing nothing until vertices and indices are consistent again');
                return new indices.constructor(0);
            }
        }

        return indices;
    },

    recalculateFrustum(camera) {
        // in the camera's own clip space: WebGPU's z range, and reversed when the buffer is
        camera.frustum.setFromProjectionMatrix(new THREE.Matrix4().multiplyMatrices(
            camera.projectionMatrix,
            camera.matrixWorldInverse,
        ), camera.coordinateSystem, camera.reversedDepth === true);
    },

    commonUpdate(config, changes, resolvedChanges, obj, K3D) {
        // metadata consumed by the GUI/python layers - nothing to rebuild on the scene
        ['name', 'group', 'custom_data', 'compression_level'].forEach((key) => {
            if (typeof (changes[key]) !== 'undefined'
                && (changes[key] === null || !changes[key].timeSeries)) {
                resolvedChanges[key] = null;
            }
        });
        if (resolvedChanges.model_matrix !== null && typeof (changes.model_matrix) !== 'undefined'
            && !changes.model_matrix.timeSeries) {
            applyModelMatrix(obj, changes.model_matrix);

            if (obj.transformControls) {
                obj.transformControls.getHelper().updateMatrixWorld();
            }

            resolvedChanges.model_matrix = null;
        }

        if (resolvedChanges.visible !== null && typeof (changes.visible) !== 'undefined'
            && !changes.visible.timeSeries) {
            obj.visible = changes.visible;

            resolvedChanges.visible = null;
        }

        if (resolvedChanges.opacity !== null && typeof (changes.opacity) !== 'undefined'
            && !changes.opacity.timeSeries && obj.material) {
            obj.material.opacity = changes.opacity;

            // an object without a side trait (surface) keeps the side its create() chose
            if (typeof (config.side) !== 'undefined') {
                obj.material.side = getSide({
                    opacity: changes.opacity, side: config.side,
                });
            }

            if (obj.material.uniforms && obj.material.uniforms.opacity) {
                obj.material.uniforms.opacity.value = changes.opacity;
            }

            if (K3D.parameters.depthPeels === 0) {
                // alpha also comes from per-point opacities and from an opacity function, the
                // same way every create() computes these two flags
                const hasAlpha = nonEmpty(config.opacities) || nonEmpty(config.opacity_function);

                obj.material.depthWrite = changes.opacity === 1.0 && !hasAlpha;
                obj.material.transparent = changes.opacity !== 1.0 || hasAlpha;
            }

            obj.material.needsUpdate = true;

            resolvedChanges.opacity = null;
        }

        if (resolvedChanges.roughness !== null && typeof (changes.roughness) !== 'undefined'
            && !changes.roughness.timeSeries && obj.material) {
            obj.material.roughness = changes.roughness;

            // bespoke shaders (points 3d impostor) read it as a uniform
            if (obj.material.uniforms && obj.material.uniforms.roughness) {
                obj.material.uniforms.roughness.value = changes.roughness;
            }
            obj.material.needsUpdate = true;

            resolvedChanges.roughness = null;
        }

        if (resolvedChanges.metalness !== null && typeof (changes.metalness) !== 'undefined'
            && !changes.metalness.timeSeries && obj.material) {
            obj.material.metalness = changes.metalness;

            if (obj.material.uniforms && obj.material.uniforms.metalness) {
                obj.material.uniforms.metalness.value = changes.metalness;
            }
            obj.material.needsUpdate = true;

            resolvedChanges.metalness = null;
        }
    },

    ensure256size(data) {
        const ret = new Float32Array(256);

        for (let i = 0; i < Math.min(256, data.length); i++) {
            ret[i] = data[i];
        }

        return ret;
    },

    getSide,
};
