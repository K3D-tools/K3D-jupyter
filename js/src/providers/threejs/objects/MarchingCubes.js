const THREE = require('three');
const BufferGeometryUtils = require('three/examples/jsm/utils/BufferGeometryUtils');
const interactionsHelper = require('../helpers/Interactions');
const marchingCubesPolygonise = require('../../../core/lib/helpers/marchingCubesPolygonise');
const yieldingLoop = require('../../../core/lib/helpers/yieldingLoop');
const { isChunked, createChunkedField } = require('../../../core/lib/helpers/chunkedField');
const { polygoniseCell, scratchFor, concat } = require('../../../core/lib/helpers/marchingCubesChunked');
const marchingCubesCompute = require('../helpers/marchingCubesCompute');
const { checkTexture3DSize } = require('../helpers/volumeField');
const {
    areAllChangesResolve, typedArrayToThree,
} = require('../helpers/Fn');
const { applyModelMatrix, commonUpdate } = require('../helpers/Fn');
const {
    scaleToRange, colormapAt, filterableScalarData, uniform, texture3D,
} = require('../helpers/nodes');
const {
    hasData, isChanged, createColormap, updateColormap, replaceTextureData,
} = require('../helpers/liveFields');

const { TSL } = THREE;

// cells from which the GPU is asked first: below, the CPU kernel is done before the answer is back
const settings = { gpuMinCells: 4e6 };

function isAttribute(config) {
    const usable = config.attribute && config.attribute.data && config.attribute.data.length > 0
        && config.color_range && config.color_range.length > 0
        && config.color_map && config.color_map.data && config.color_map.data.length > 0;

    // the attribute is sampled as a 3D field over the same grid as scalar_field. A flat array
    // built a 1 x 1 x N texture - past MAX_3D_TEXTURE_SIZE for any real field, which leaves the
    // surface in one colour with nothing said.
    if (usable && (!config.attribute.shape || config.attribute.shape.length !== 3)) {
        console.warn('K3D.marching_cubes: attribute is sampled as a 3D field on the same grid as '
            + `scalar_field; an array of shape ${JSON.stringify(config.attribute.shape)} is not `
            + 'one and is ignored');

        return false;
    }

    return usable;
}

// the cells along an axis: the spacings given for it, or equal steps over 0..1 when there are none
function cellsAlong(spacings, count) {
    if (count > 0 && spacings && spacings.shape && spacings.shape[0] === count) {
        return { steps: spacings.data, size: spacings.data.reduce((p, v) => p + v, 0) };
    }

    // float64 so an even step is not rounded to float32
    // no cells at all (count is -1) in a chunked field with nothing in it: an empty surface
    return { steps: new Float64Array(Math.max(count, 0)).fill(1.0 / count), size: 1.0 };
}

/**
 * Where every vertex reads the attribute: its place among the grid nodes, which are the texel
 * centres. Linear within a cell, and a triangle lies in one, so it interpolates exactly.
 */
function fieldCoordinates(positions, axes, shape) {
    const coords = new Float32Array(positions.length);

    axes.forEach(({ steps }, axis) => {
        const cells = steps.length;
        const texels = shape[2 - axis];
        const nodes = new Float64Array(cells + 1);

        steps.forEach((step, k) => {
            nodes[k + 1] = nodes[k] + step;
        });

        for (let i = axis; i < positions.length; i += 3) {
            let low = 0;
            let high = Math.max(cells - 1, 0);

            while (low < high) {
                const middle = (low + high + 1) >> 1;

                if (nodes[middle] <= positions[i]) {
                    low = middle;
                } else {
                    high = middle - 1;
                }
            }

            const within = steps[low] > 0 ? (positions[i] - nodes[low]) / steps[low] : 0;
            const along = cells > 0 ? (low + Math.min(Math.max(within, 0), 1)) / cells : 0;

            coords[i] = (along * (texels - 1) + 0.5) / texels;
        }
    });

    return coords;
}

/**
 * Loader strategy to handle Marching Cubes object
 * @method MarchingCubes
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @return {Object} 3D object ready to render
 */
module.exports = {
    settings,

    create(config, K3D) {
        config.visible = typeof (config.visible) !== 'undefined' ? config.visible : true;
        config.color = typeof (config.color) !== 'undefined' ? config.color : 255;
        config.wireframe = typeof (config.wireframe) !== 'undefined' ? config.wireframe : false;
        config.flat_shading = typeof (config.flat_shading) !== 'undefined' ? config.flat_shading : true;
        config.opacity = typeof (config.opacity) !== 'undefined' ? config.opacity : 1.0;
        config.roughness = typeof (config.roughness) !== 'undefined' ? config.roughness : 0.4;
        config.metalness = typeof (config.metalness) !== 'undefined' ? config.metalness : 0.0;

        return new Promise((resolve) => {
            // a field given as chunks of a mostly empty space is walked chunk by chunk
            const field = isChunked(config) ? createChunkedField(config) : null;
            const scalarField = field ? null : config.scalar_field.data;
            const width = field ? field.size[0] : config.scalar_field.shape[2];
            const height = field ? field.size[1] : config.scalar_field.shape[1];
            const length = field ? field.size[2] : config.scalar_field.shape[0];
            const { level } = config;
            const MaterialConstructor = config.wireframe ? THREE.MeshBasicMaterial : THREE.MeshStandardMaterial;
            const colorRange = config.color_range;
            const colored = Boolean(isAttribute(config));
            const hasOpacityFunction = colored && hasData(config.opacity_function);
            const side = config.wireframe ? THREE.FrontSide : THREE.DoubleSide;
            let material = new MaterialConstructor(config.wireframe ? {
                color: config.color,
                side,
                wireframe: true,
                opacity: config.opacity,
            } : {
                color: config.color,
                emissive: 0,
                roughness: config.roughness,
                metalness: config.metalness,
                side,
                flatShading: config.flat_shading,
                wireframe: false,
                opacity: config.opacity,
            });
            let geometry = new THREE.BufferGeometry();
            let object;
            let z = 0;
            const polygonise = marchingCubesPolygonise;
            const peel = K3D.parameters.depthPeels !== 0;

            if (colored) {
                checkTexture3DSize(config.attribute.shape, K3D);

                const colormap = createColormap(config);
                const texture = new THREE.Data3DTexture(
                    filterableScalarData(config.attribute.data),
                    config.attribute.shape[2],
                    config.attribute.shape[1],
                    config.attribute.shape[0],
                );
                texture.format = THREE.RedFormat;
                texture.type = typedArrayToThree(texture.image.data.constructor);

                texture.generateMipmaps = false;
                texture.minFilter = THREE.LinearFilter;
                texture.magFilter = THREE.LinearFilter;
                texture.wrapT = THREE.ClampToEdgeWrapping;
                texture.wrapS = THREE.ClampToEdgeWrapping;
                texture.needsUpdate = true;

                // A real MeshStandardMaterial with the volume-texture colouring as its colour
                // node - environment lighting and future three upgrades apply untouched.
                material = new THREE.MeshStandardMaterial({
                    roughness: config.roughness,
                    metalness: config.metalness,
                    side,
                    wireframe: config.wireframe,
                    flatShading: config.flat_shading,
                    opacity: config.opacity,
                });

                const volumeNode = texture3D(texture);
                const colormapNode = TSL.texture(colormap);

                material.uniforms = {
                    low: uniform(colorRange[0]),
                    high: uniform(colorRange[1]),
                    volumeTexture: volumeNode,
                    colormap: colormapNode,
                };

                const at = TSL.attribute('k3dFieldCoord', 'vec3');
                const { low, high } = material.uniforms;
                const scaled = TSL.clamp(scaleToRange(volumeNode.sample(at).x, low, high), 0.01, 0.99);
                const texel = colormapAt(colormapNode, scaled);

                material.colorNode = TSL.vec4(texel.rgb, texel.a);
            }

            if (!peel) {
                material.depthWrite = (config.opacity === 1.0 && !hasOpacityFunction);
                material.transparent = (config.opacity !== 1.0 || hasOpacityFunction);
            } else {
                material.blending = THREE.NoBlending;
                K3D.peelMaterial(material);
            }

            const axes = [
                cellsAlong(config.spacings_x, width - 1),
                cellsAlong(config.spacings_y, height - 1),
                cellsAlong(config.spacings_z, length - 1),
            ];
            const [stepsX, stepsY, stepsZ] = axes.map(({ steps }) => steps);
            const mesh = { data: new Float32Array(1 << 16), length: 0 };

            const marchLayer = function (i) {
                polygonise(mesh, scalarField, level, width, height, i, z, stepsX, stepsY, stepsZ[i]);
                z += stepsZ[i];
            };

            const finish = (positions) => {
                const [sizeX, sizeY, sizeZ] = axes.map(({ size }) => size);

                geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));

                if (config.flat_shading === false) {
                    // the spacings set the units here: the default 1e-4 would weld small cells together
                    geometry = BufferGeometryUtils.mergeVertices(geometry, 1e-4 * Math.min(sizeX, sizeY, sizeZ));
                    geometry.computeVertexNormals();
                }

                if (colored) {
                    geometry.setAttribute('k3dFieldCoord', new THREE.BufferAttribute(
                        fieldCoordinates(geometry.attributes.position.array, axes, config.attribute.shape),
                        3,
                    ));
                }

                geometry.boundingSphere = new THREE.Sphere(
                    new THREE.Vector3(0.5 * sizeX, 0.5 * sizeY, 0.5 * sizeZ),
                    new THREE.Vector3(0.5 * sizeX, 0.5 * sizeY, 0.5 * sizeZ).length(),
                );

                geometry.boundingBox = new THREE.Box3(
                    new THREE.Vector3(0.0, 0.0, 0.0),
                    new THREE.Vector3(sizeX, sizeY, sizeZ),
                );

                object = new THREE.Mesh(geometry, material);
                object.scale.set(1.0 / sizeX, 1.0 / sizeY, 1.0 / sizeZ);
                object.initialScale = object.scale.clone();

                interactionsHelper.init(config, object, K3D);

                object.position.set(-0.5, -0.5, -0.5);
                object.initialPosition = object.position.clone();
                applyModelMatrix(object, config.model_matrix);

                object.onRemove = function () {
                    const uniforms = object.material.uniforms;

                    if (!uniforms) {
                        return;
                    }

                    if (uniforms.volumeTexture && uniforms.volumeTexture.value) {
                        uniforms.volumeTexture.value.dispose();
                        uniforms.volumeTexture.value = undefined;
                    }

                    if (uniforms.colormap && uniforms.colormap.value) {
                        uniforms.colormap.value.dispose();
                        uniforms.colormap.value = undefined;
                    }
                };

                resolve(object);
            };

            if (field) {
                const cells = field.cells(1);
                const scratch = scratchFor(field);
                const parts = [];

                yieldingLoop(
                    cells.length,
                    8,
                    (n) => {
                        const part = polygoniseCell(field, cells[n], level, scratch);

                        if (part) {
                            parts.push(part);
                        }
                    },
                    () => finish(concat(parts)),
                );
            } else {
                const marchOnCPU = () => {
                    yieldingLoop(length - 1, 5, marchLayer, () => finish(mesh.data.slice(0, mesh.length)));
                };

                if ((width - 1) * (height - 1) * (length - 1) < settings.gpuMinCells) {
                    marchOnCPU();
                } else {
                    const world = K3D.getWorld();
                    const dense = {
                        data: scalarField, width, height, length, level, stepsX, stepsY, stepsZ,
                    };

                    // the backend is known only once the renderer is up
                    world.ready.then(() => (marchingCubesCompute.supports(world.renderer, dense)
                        ? marchingCubesCompute.polygonise(world.renderer, dense) : null)).catch((failure) => {
                        console.warn('K3D.marching_cubes: the GPU kernel failed, the CPU one takes over.', failure);

                        return null;
                    }).then((positions) => (positions === null ? marchOnCPU() : finish(positions)));
                }
            }
        });
    },

    update(config, changes, obj, K3D) {
        const resolvedChanges = {};

        if (typeof (changes.color) !== 'undefined' && !changes.color.timeSeries) {
            // the colormap variant colours from the volume texture - a no-op, same as create
            if (!(obj.material.uniforms && obj.material.uniforms.colormap) && obj.material.color) {
                obj.material.color.set(changes.color);
            }
            resolvedChanges.color = null;
        }

        interactionsHelper.update(config, changes, resolvedChanges, obj);

        if (isChanged(changes, 'attribute') && obj.material.uniforms
            && replaceTextureData(obj.material.uniforms.volumeTexture.value, changes.attribute)) {
            resolvedChanges.attribute = null;
        }

        if (obj.material.uniforms
            && typeof (changes.color_range) !== 'undefined' && !changes.color_range.timeSeries) {
            obj.material.uniforms.low.value = changes.color_range[0];
            obj.material.uniforms.high.value = changes.color_range[1];

            resolvedChanges.color_range = null;
        }

        if (obj.material.uniforms) {
            updateColormap(config, changes, resolvedChanges, obj.material.uniforms.colormap.value);
        }

        commonUpdate(config, changes, resolvedChanges, obj, K3D);

        if (areAllChangesResolve(changes, resolvedChanges)) {
            return Promise.resolve({ json: config, obj });
        }
        return false;
    },
};
