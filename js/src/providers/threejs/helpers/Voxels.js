const THREE = require('three');
const threeMeshBVH = require('three-mesh-bvh');
const MeshLine = require('./THREE.MeshLine')(THREE);
const yieldingLoop = require('../../../core/lib/helpers/yieldingLoop');
const voxelMeshGenerator = require('../../../core/lib/helpers/voxelMeshGenerator');
const interactionsVoxels = require('../interactions/Voxels');
const buffer = require('../../../core/lib/helpers/buffer');
const Fn = require('./Fn');

// voxels along an edge whose chunks share one outline mesh: the span of one regular chunk
const OUTLINE_CELL = 96;
// of the faces' opacity
const OUTLINE_OPACITY = 0.75;

// a tenth of a voxel, in the world: the ribbon's width does not go through the model matrix
function outlineWidth(config, voxelSize) {
    return Fn.modelMatrix(config.model_matrix).getMaxScaleOnAxis()
        / (Math.max(voxelSize.width, voxelSize.height, voxelSize.length) * 10);
}

function createOutlineMaterial(K3D, config, voxelSize) {
    const material = new MeshLine.MeshLineMaterial({
        color: new THREE.Color(config.outlines_color),
        opacity: OUTLINE_OPACITY * config.opacity,
        sizeAttenuation: true,
        depthWrite: false,
        transparent: true,
        lineWidth: outlineWidth(config, voxelSize),
        resolution: new THREE.Vector2(K3D.getWorld().width, K3D.getWorld().height),
        side: THREE.DoubleSide,
    }, K3D);

    material.userData = { outline: true };

    return material;
}

// the outlines of every chunk in a cell as one mesh: a draw per chunk is what they cost
function createOutlineBatches(K3D, config, object) {
    const cells = new Map();
    const dirty = new Set();
    const material = createOutlineMaterial(K3D, config, object.voxelSize);
    const dims = [object.voxelSize.width, object.voxelSize.height, object.voxelSize.length];

    // a peeled layer keeps the nearest fragment; unsorted within a cell, only the depth test can
    if (K3D.parameters.depthPeels > 0) {
        material.depthWrite = true;
    }

    function drop(chunkObject) {
        const cell = cells.get(chunkObject.outlineCell);

        if (cell && cell.chunks.delete(chunkObject)) {
            dirty.add(chunkObject.outlineCell);
        }
    }

    return {
        material,

        set(chunkObject, outlines) {
            const { offset } = chunkObject.voxel.chunk;
            const index = [0, 1, 2].map((i) => Math.floor(offset[i] / OUTLINE_CELL));
            const key = index.join(',');

            if (!outlines || outlines.length === 0) {
                drop(chunkObject);

                return;
            }

            if (!cells.has(key)) {
                cells.set(key, { index, chunks: new Map(), mesh: null });
            }

            // chunk space -> cell space
            const shift = index.map((v, i) => (offset[i] - v * OUTLINE_CELL) / dims[i]);
            const data = new Float32Array(outlines.length);

            for (let i = 0; i < data.length; i += 3) {
                data[i] = outlines[i] + shift[0];
                data[i + 1] = outlines[i + 1] + shift[1];
                data[i + 2] = outlines[i + 2] + shift[2];
            }

            chunkObject.outlineCell = key;
            cells.get(key).chunks.set(chunkObject, data);
            dirty.add(key);
        },

        remove: drop,

        flush() {
            dirty.forEach((key) => {
                const cell = cells.get(key);
                let length = 0;
                let at = 0;

                cell.chunks.forEach((data) => {
                    length += data.length;
                });

                if (cell.mesh) {
                    cell.mesh.geometry.dispose();
                }

                if (length === 0) {
                    if (cell.mesh) {
                        object.remove(cell.mesh);
                    }

                    cells.delete(key);

                    return;
                }

                const merged = new Float32Array(length);
                const line = new MeshLine.MeshLine();

                cell.chunks.forEach((data) => {
                    merged.set(data, at);
                    at += data.length;
                });

                line.setGeometry(merged, true);
                line.geometry.computeBoundingSphere();
                line.geometry.computeBoundingBox();

                if (cell.mesh) {
                    cell.mesh.geometry = line.geometry;
                } else {
                    cell.mesh = new THREE.Mesh(line.geometry, material);
                    cell.mesh.position.set(
                        (cell.index[0] * OUTLINE_CELL) / dims[0],
                        (cell.index[1] * OUTLINE_CELL) / dims[1],
                        (cell.index[2] * OUTLINE_CELL) / dims[2],
                    );
                    cell.mesh.updateMatrix();
                    object.add(cell.mesh);
                    // the scene bounds are read before the next frame would update it
                    cell.mesh.updateMatrixWorld(true);
                }
            });

            dirty.clear();
        },
    };
}

function setBlending(material, opacity) {
    material.depthWrite = opacity === 1.0;
    material.transparent = opacity !== 1.0;
}

function getVoxelChunkObject(K3D, config, voxelSize, mergedOutlines, chunkStructure) {
    const geometry = new THREE.BufferGeometry();
    const voxelsChunkObject = new THREE.Object3D();
    const MaterialConstructor = config.wireframe ? THREE.MeshBasicMaterial : THREE.MeshStandardMaterial;
    let line;
    let material;

    voxelsChunkObject.position.set(
        chunkStructure.offset[0] / (voxelSize.width),
        chunkStructure.offset[1] / (voxelSize.height),
        chunkStructure.offset[2] / (voxelSize.length),
    );
    voxelsChunkObject.updateMatrix();

    geometry.setAttribute(
        'position',
        new THREE.BufferAttribute(new Float32Array(chunkStructure.vertices), 3),
    );
    geometry.setAttribute(
        'color',
        new THREE.BufferAttribute(new Float32Array(chunkStructure.colors), 3),
    );

    geometry.computeBoundingSphere();
    geometry.computeBoundingBox();

    material = new MaterialConstructor(config.wireframe ? {
        vertexColors: true,
        opacity: config.opacity,
        side: THREE.DoubleSide,
        wireframe: true,
    } : {
        vertexColors: true,
        flatShading: true,
        roughness: typeof (config.roughness) !== 'undefined' ? config.roughness : 0.4,
        metalness: typeof (config.metalness) !== 'undefined' ? config.metalness : 0.0,
        opacity: config.opacity,
        side: THREE.DoubleSide,
        wireframe: false,
    });

    if (K3D.parameters.depthPeels === 0) {
        setBlending(material, config.opacity);
    } else {
        material.blending = THREE.NoBlending;
        K3D.peelMaterial(material);
        material.userData.k3dPeelDepthOut = true;
    }

    voxelsChunkObject.add(new THREE.Mesh(
        geometry,
        material,
    ));

    if (mergedOutlines) {
        voxelsChunkObject.outlines = chunkStructure.outlines;
    } else if (config.outlines && !config.wireframe) {
        line = new MeshLine.MeshLine();
        material = createOutlineMaterial(K3D, config, voxelSize);

        line.setGeometry(new Float32Array(chunkStructure.outlines), true);
        line.geometry.computeBoundingSphere();
        line.geometry.computeBoundingBox();

        voxelsChunkObject.add(new THREE.Mesh(line.geometry, material));
    }

    return voxelsChunkObject;
}

function rebuildChunk(object, forRebuild) {
    const idsMap = {};

    object.children.forEach((g) => {
        if (g.voxel) {
            idsMap[g.voxel.chunk.id] = g;
        }
    });

    forRebuild.forEach((id) => {
        const mesh = idsMap[id];
        let newMesh;

        if (mesh) {
            newMesh = mesh.voxel.getVoxelChunkObject(mesh.voxel.generate());

            for (let j = 0; j < mesh.children.length; j++) {
                mesh.children[j].geometry.dispose();
                mesh.children[j].geometry = newMesh.children[j].geometry;
                newMesh.children[j].material.dispose();
            }

            // the rebuilt geometry arrives without the BVH addChunk gave it, and edit mode
            // raycasts this chunk on every pointer move
            const { geometry } = mesh.children[0];

            if (geometry.attributes.position.count > 0) {
                geometry.boundsTree = new threeMeshBVH.MeshBVH(geometry);
            }

            if (object.outlineBatches) {
                object.outlineBatches.set(mesh, newMesh.outlines);
            }
        }
    });

    if (object.outlineBatches) {
        object.outlineBatches.flush();
    }

    forRebuild.clear();
}

// a chunk edited live that was moved or resized: its mesh and its map were made for another place
function isElsewhere({ offset, size }, { coord, voxels }) {
    return Boolean(coord && voxels.shape)
        && [0, 1, 2].some((axis) => offset[axis] !== coord.data[axis] || size[axis] !== voxels.shape[2 - axis]);
}

module.exports = {
    create(config, voxelsChunks, size, K3D) {
        const forRebuild = new Set();

        return new Promise((resolve) => {
            let colorMap;
            const object = new THREE.Group();
            let voxelChunkObject;

            // the chunks added or remeshed later read it too: update() keeps it current
            object.voxelConfig = config;

            const rollOverMesh = new THREE.Mesh(
                new THREE.BoxGeometry(1.2 / size[0], 1.2 / size[1], 1.2 / size[2])
                    .translate(0.5 / size[0], 0.5 / size[1], 0.5 / size[2]),
                new THREE.MeshBasicMaterial({ color: 0xff0000, opacity: 0.5, transparent: true }),
            );
            const { colorsToFloat32Array } = buffer;
            let viewModelistenerId;
            let resizelistenerId;
            let outlinesListenerId;

            config.opacity = typeof (config.opacity) !== 'undefined' ? config.opacity : 1.0;
            config.visible = typeof (config.visible) !== 'undefined' ? config.visible : true;
            config.wireframe = typeof (config.wireframe) !== 'undefined' ? config.wireframe : false;
            config.outlines = typeof (config.outlines) !== 'undefined' ? config.outlines : true;
            config.outlines_color = typeof (config.outlines_color) !== 'undefined' ? config.outlines_color : 0;

            colorMap = config.color_map.data || [16711680, 65280, 255, 16776960, 16711935, 65535];
            colorMap = colorsToFloat32Array(colorMap);

            object.rollOverMaterial = rollOverMesh.material;
            object.holdRemeshing = config._hold_remeshing || false;
            object.voxelSize = { width: size[0], height: size[1], length: size[2] };

            object.rebuildChunk = function () {
                rebuildChunk(object, forRebuild);
                K3D.render();
            };

            object.updateChunk = function (chunk, skipNeighbours) {
                object.children.some((obj) => {
                    if (obj.voxel && obj.voxel.chunk.id === chunk.id) {
                        if (object.replaceChunk && isElsewhere(obj.voxel.chunk, chunk)) {
                            object.replaceChunk(chunk.id);

                            return true;
                        }

                        obj.voxel.chunk.voxels.data = chunk.voxels.data;

                        forRebuild.add(chunk.id);

                        if (!skipNeighbours) {
                            obj.voxel.chunk.voxels.neighbours.forEach((n) => {
                                forRebuild.add(n.id);
                            });
                        }

                        if (!object.holdRemeshing) {
                            object.rebuildChunk();
                        }

                        return true;
                    }

                    return false;
                });
            };

            // the greedy mesher bakes opacity < 1.0 into the geometry itself
            object.userData.builtTransparent = config.opacity < 1.0;

            // blended over transparent faces the outlines are sorted chunk by chunk, so they
            // are merged only where their order cannot show: opaque faces, or peeled layers
            if (config.outlines && !config.wireframe
                && (config.opacity >= 1.0 || K3D.parameters.depthPeels > 0)) {
                object.outlineBatches = createOutlineBatches(K3D, config, object);
            }
            object.voxelsChunks = voxelsChunks;
            object.paint = interactionsVoxels.paint.bind(null, object);
            object.addChunk = function (chunk) {
                const generate = voxelMeshGenerator.initializeGreedyVoxelMesh(
                    chunk,
                    colorMap,
                    object.voxelSize,
                    config.outlines,
                    config.opacity < 1.0,
                );
                let chunkData;

                if (object.holdRemeshing) {
                    chunkData = {
                        offset: chunk.offset,
                        vertices: [],
                        colors: [],
                        outlines: [],
                    };
                } else {
                    chunkData = generate();
                }

                const merged = !!object.outlineBatches;

                voxelChunkObject = getVoxelChunkObject(K3D, config, object.voxelSize, merged, chunkData);

                voxelChunkObject.voxel = {
                    generate,
                    chunk,
                    getVoxelChunkObject: getVoxelChunkObject.bind(this, K3D, config, object.voxelSize, merged),
                };

                if (merged) {
                    object.outlineBatches.set(voxelChunkObject, voxelChunkObject.outlines);
                }

                if (chunkData.vertices.length > 0) {
                    voxelChunkObject.children[0].geometry.boundsTree = new threeMeshBVH.MeshBVH(
                        voxelChunkObject.children[0].geometry,
                    );

                    // var helper = new threeMeshBVH.Visualizer(voxelChunkObject.children[0]);
                    // helper.depth = 40;
                    // helper.update();
                    // voxelChunkObject.children[0].add(helper);
                }

                voxelChunkObject.children[0].interactions = interactionsVoxels(
                    object,
                    voxelChunkObject,
                    rollOverMesh,
                    K3D,
                );

                object.add(voxelChunkObject);

                return voxelChunkObject;
            };

            yieldingLoop(voxelsChunks.length, 20, (index) => {
                object.addChunk(voxelsChunks[index]);
            }, () => {
                object.position.set(-0.5, -0.5, -0.5);
                object.initialPosition = object.position.clone();
                Fn.applyModelMatrix(object, config.model_matrix);

                rollOverMesh.visible = false;
                rollOverMesh.geometry.computeBoundingSphere();
                rollOverMesh.geometry.computeBoundingBox();

                object.add(rollOverMesh);
                object.updateMatrixWorld();

                viewModelistenerId = K3D.on(K3D.events.VIEW_MODE_CHANGE, () => {
                    rollOverMesh.visible = false;
                });

                if (object.outlineBatches) {
                    object.outlineBatches.flush();
                    // edits remesh chunk by chunk: their cells are rebuilt once, before the frame
                    outlinesListenerId = K3D.on(K3D.events.BEFORE_RENDER, object.outlineBatches.flush);
                }

                const refreshResolution = () => {
                    if (object.outlineBatches) {
                        const { resolution } = object.outlineBatches.material.uniforms;

                        resolution.value.x = K3D.getWorld().width;
                        resolution.value.y = K3D.getWorld().height;
                    }

                    object.children.forEach((obj) => {
                        if (obj.children[1]) {
                            // update outlines
                            obj.children[1].material.uniforms.resolution.value.x = K3D.getWorld().width;
                            obj.children[1].material.uniforms.resolution.value.y = K3D.getWorld().height;
                        }
                    });
                };

                resizelistenerId = K3D.on(K3D.events.RESIZED, refreshResolution);
                // the plot may have been resized while the chunks were being meshed
                refreshResolution();

                object.onRemove = function () {
                    K3D.off(K3D.events.VIEW_MODE_CHANGE, viewModelistenerId);
                    K3D.off(K3D.events.RESIZED, resizelistenerId);

                    if (outlinesListenerId !== undefined) {
                        K3D.off(K3D.events.BEFORE_RENDER, outlinesListenerId);
                    }
                };

                resolve(object);
            });
        });
    },

    /**
     * The update() every voxel object shares. `own` resolves the traits of one type.
     */
    update(config, changes, obj, K3D, own) {
        const resolvedChanges = {};
        const keys = ['opacity', 'roughness', 'metalness', 'model_matrix']
            .filter((key) => Fn.hasChanged(changes, key));

        // the greedy mesher bakes opacity < 1.0 into the geometry - crossing 1.0 rebuilds
        if (keys.includes('opacity') && (changes.opacity < 1.0) !== obj.userData.builtTransparent) {
            return false;
        }

        keys.forEach((key) => {
            obj.voxelConfig[key] = changes[key];
        });

        if (keys.length > 0) {
            const { opacity } = obj.voxelConfig;

            obj.traverse(({ material }) => {
                if (!material || material === obj.rollOverMaterial) {
                    return;
                }

                if (material.userData.outline) {
                    material.uniforms.opacity.value = opacity * OUTLINE_OPACITY;
                    material.opacity = opacity * OUTLINE_OPACITY;
                    material.uniforms.lineWidth.value = outlineWidth(obj.voxelConfig, obj.voxelSize);

                    return;
                }

                material.opacity = opacity;

                if (K3D.parameters.depthPeels === 0) {
                    setBlending(material, opacity);
                }

                ['roughness', 'metalness'].forEach((key) => {
                    if (keys.includes(key) && material[key] !== undefined) {
                        material[key] = changes[key];
                    }
                });
            });

            keys.filter((key) => key !== 'model_matrix').forEach((key) => {
                resolvedChanges[key] = null;
            });
        }

        if (own) {
            own(resolvedChanges);
        }

        Fn.commonUpdate(config, changes, resolvedChanges, obj, K3D);

        if (Fn.areAllChangesResolve(changes, resolvedChanges)) {
            return Promise.resolve({ json: config, obj });
        }

        return false;
    },

    generateRegularChunks(chunkSize, shape, voxels) {
        const chunkList = [];
        const sizeX = Math.ceil(shape[2] / chunkSize);
        const sizeY = Math.ceil(shape[1] / chunkSize);
        const sizeZ = Math.ceil(shape[0] / chunkSize);
        let x;
        let y;
        let z;
        let
            i;

        for (x = 0, i = 0; x < sizeX; x++) {
            for (y = 0; y < sizeY; y++) {
                for (z = 0; z < sizeZ; z++, i++) {
                    chunkList.push({
                        voxels,
                        size: [
                            shape[2] - (x + 1) * chunkSize > 0 ? chunkSize : shape[2] - x * chunkSize,
                            shape[1] - (y + 1) * chunkSize > 0 ? chunkSize : shape[1] - y * chunkSize,
                            shape[0] - (z + 1) * chunkSize > 0 ? chunkSize : shape[0] - z * chunkSize,
                        ],
                        offset: [x * chunkSize, y * chunkSize, z * chunkSize],
                        multiple: 1,
                        idx: i,
                    });
                }
            }
        }

        return chunkList;
    },
};
