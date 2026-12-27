const loader = require('../lib/Loader');
const objectsGUIProvider = require('../lib/objectsGUIprovider');
const timeSeries = require('../lib/timeSeries');
const serialize = require('../lib/helpers/serialize');
const { hasColorRange } = require('../lib/colorMapLegend');
const _ = require('../../lodash');

/**
 * Objects of the plot: loading, updating in place, removing.
 * @memberof K3D.Core
 * @param {Object} self the K3D instance the methods are added to
 * @param {Object} context what the constructor shares with its parts
 */
module.exports = function objectsApi(self, context) {
    const { world, GUI, dispatch } = context;

    let objectIndex = 1;

    // loads finish out of order: one lands only if nothing newer was applied to its id
    let sequence = 0;
    const applied = {};
    const inFlight = new Set();
    // the loader hands back the json it was given: a proxy tells which request that was
    const requestOf = new WeakMap();

    function isCurrent(request) {
        return !(applied[request.id] > request.number);
    }

    function startLoad(jsons, changes, { isNew = false, atSetTime = false } = {}) {
        const requests = jsons.map((json) => {
            sequence += 1;

            const request = {
                id: json.id, json, number: sequence, changes, isNew,
            };
            const handle = new Proxy(json, {});

            requestOf.set(handle, request);

            return { request, handle };
        });
        const data = {
            objects: requests.map(({ handle }) => handle),
            atSetTime,
            // an object about to be replaced is not updated: the new one would land over the update
            replaced: new Set(Array.from(inFlight).filter((r) => r.creates && isCurrent(r)).map((r) => r.id)),
            created: new Set(),
        };

        if (changes) {
            data.changes = [changes];
        }

        const loading = loader(self, data);

        requests.forEach(({ request }) => {
            request.creates = data.created.has(request.id);
            request.loading = loading;
            inFlight.add(request);
        });

        return loading.then((objects) => objects.map((object) => {
            if (!object) {
                return null;
            }

            const request = requestOf.get(object.json)
                || requests.find(({ handle }) => handle.id === object.json.id).request;

            return { request, json: request.json, obj: object.obj };
        })).finally(() => {
            requests.forEach(({ request }) => inFlight.delete(request));
        });
    }

    // what a reload still under way was to change goes along, or it would be lost with it
    function withPendingChanges(json, changes) {
        const pending = Array.from(inFlight).filter((request) => request.id === json.id
            && !request.isNew && isCurrent(request)).map((request) => request.changes);

        if (pending.every((c) => !c) && (!changes || pending.length === 0)) {
            return changes;
        }

        // no changes given means a new moment of the time series
        return Object.assign({}, ...pending.concat(changes).map((c) => c
            || _.pickBy(json, (value, key) => key !== 'custom_data' && value && value.timeSeries)));
    }

    // the object of a finished load takes its place in the registry; false when it came too late
    function register(object) {
        const { request, json } = object;

        if (!isCurrent(request)) {
            return false;
        }

        applied[json.id] = request.number;
        world.ObjectsListJson[json.id] = json;
        world.ObjectsById[json.id] = object.obj;

        return true;
    }

    // which of the objects came first, by id: what draws first where nothing else decides
    const drawingOrder = new Map();
    let drawnObjects = 0;

    function supersedeLoads(id) {
        sequence += 1;
        applied[id] = sequence;
    }

    function disposeObject(object) {
        if (object.onRemove) {
            object.onRemove();
        }

        // Deleting an object in manipulate mode would otherwise leave its gizmo in the scene.
        if (object.transformControls) {
            world.removeGizmo(object);
        }

        // Voxels, vectors and labels nest their meshes in a group, which carries no geometry
        // or material of its own, so disposing only the top level released nothing for them.
        object.traverse((node) => {
            // every Sprite draws one geometry three keeps for all of them: disposed, the
            // WebGPU backend destroys its buffers under the sprites still on screen
            if (node.geometry && !node.isSprite) {
                node.geometry.dispose();
            }

            if (node.userData.k3dAODepthMaterial) {
                node.userData.k3dAODepthMaterial.dispose();
            }

            if (node.material) {
                [].concat(node.material).forEach((material) => {
                    const { k3dColorMap } = material.userData;

                    [...Object.values(material), k3dColorMap && k3dColorMap.value].forEach((value) => {
                        if (value && value.isTexture) {
                            value.dispose();
                        }
                    });

                    if (material.uniforms && material.uniforms.colormap && material.uniforms.colormap.value) {
                        material.uniforms.colormap.value.dispose();
                    }

                    material.dispose();
                });
            }
        });

        if (object.mesh) {
            object.mesh.dispose();
        }
    }

    function removeObjectFromScene(id) {
        const object = self.Provider.Helpers.getObjectById(world, id);

        if (object) {
            world.K3DObjects.remove(object);
            delete world.ObjectsById[id];
            disposeObject(object);
        }
    }

    let fittingSceneData = null;

    // the grid and the camera planes follow an edit; null when they still fit the scene. Edits
    // coming faster than the grid is built share one rebuild and at most one more after it
    function fitSceneData() {
        if (fittingSceneData === null && self.parameters.renderOnChange && self.sceneDataOutdated()) {
            if (!self.parameters.gridVisible) {
                self.fitCameraPlanes();

                return null;
            }

            fittingSceneData = self.rebuildSceneData().finally(() => {
                fittingSceneData = null;
            }).then(fitSceneData);
        }

        return fittingSceneData;
    }

    // for what kept the scene data from following the scene: a hidden grid, renderOnChange off
    self.fitSceneData = fitSceneData;

    // what an object looks like, never how much room it takes
    const LOOKS = ['color', 'colors', 'color_map', 'color_range', 'opacity', 'opacities', 'opacity_function',
        'roughness', 'metalness', 'emissive', 'emissive_intensity', 'name', 'group'];
    let checking = null;

    // resolves once the grid fits: the frame itself is not waited for
    function refreshAfterEdit(changes) {
        if (changes && Object.keys(changes).every((key) => LOOKS.indexOf(key) !== -1)) {
            self.refreshAfterObjectsChange(true);

            return Promise.resolve();
        }

        // the check goes through every object: one for all the edits of a burst
        if (checking === null) {
            checking = Promise.resolve().then(() => {
                checking = null;

                return fitSceneData();
            });
        }

        return checking.then(() => {
            self.refreshAfterObjectsChange(true);
        });
    }

    self.refreshAfterObjectsChange = function (isUpdate, force) {
        if (self.parameters.renderOnChange || force) {
            if (!isUpdate) {
                self.getWorld().setCameraToFitScene();
                self.applyCameraAnimation();
            }

            if (GUI.controls) {
                timeSeries.refreshTimeScale(self, GUI);
            }

            if (!isUpdate) {
                return self.rebuildSceneData().then(self.render.bind(null, true));
            }
            return self.render(true);
        }

        return false;
    };

    /**
     * Set renderable objects ids
     * @memberof K3D.Core
     */
    self.setHiddenObjectIds = function (list) {
        self.parameters.hiddenObjectIds = list;

        self.render();
    };

    /**
     * Add or update object to K3D objects in current world
     * @memberof K3D.Core
     * @param {Object} object
     * @param {Object} K3DObject
     */
    self.addOrUpdateObject = function (object, K3DObject) {
        const request = requestOf.get(object);

        if (request && !isCurrent(request)) {
            disposeObject(K3DObject);

            return objectIndex;
        }

        try {
            removeObjectFromScene(object.id);
        } catch (e) {
            // nothing
        }

        // skip non-webgl objects
        if (object.type !== 'Text' && object.type !== 'Text2d') {
            // a rebuilt or shown again object keeps its place among the others
            if (!drawingOrder.has(object.id)) {
                drawnObjects += 1;
                drawingOrder.set(object.id, drawnObjects);
            }

            K3DObject.k3dOrder = drawingOrder.get(object.id);
            world.K3DObjects.add(K3DObject);
        }

        // registered here, at add time - not only in reload's .then. Two overlapping
        // creates for the same id (GUI change + model echo) must see each other, or the
        // earlier instance stays in the scene as an unremovable orphan
        if (typeof (object.id) !== 'undefined') {
            if (request) {
                applied[object.id] = request.number;
            } else {
                supersedeLoads(object.id);
            }

            world.ObjectsById[object.id] = K3DObject;
        }

        objectIndex += 1;

        self.heavyOperationSync = true;

        return objectIndex;
    };

    /**
     * Get Object instance by id
     * @memberof K3D.Core
     * @param {Number} id
     */
    self.getObjectById = function (id) {
        return self.Provider.Helpers.getObjectById(world, id);
    };

    /**
     * Set ChunkList
     * @memberof K3D.Core
     * @param {Object} json
     */
    self.setChunkList = function (json) {
        world.chunkList = json;
    };

    /**
     * Add a voxel chunk, for the groups that name it in chunks_ids, or replace the one of its id
     * @memberof K3D.Core
     * @param {Object} chunk as serialized
     */
    self.setChunk = function (chunk) {
        const attributes = Object.keys(chunk).reduce((prev, key) => {
            prev[key] = serialize.deserialize(chunk[key]);

            return prev;
        }, {});
        const isKnown = Boolean(world.chunkList[attributes.id]);

        world.chunkList[attributes.id] = { attributes };

        if (isKnown) {
            self.updateChunk(attributes);
        }
    };

    /**
     * Bring a chunk that was edited up to date in the groups that name it
     * @memberof K3D.Core
     * @param {Object} attributes of the chunk, deserialized
     */
    self.updateChunk = function (attributes) {
        const names = (json) => Array.from((json && json.chunks_ids) || []).indexOf(attributes.id) !== -1;
        const update = (id) => {
            const object = self.getObjectById(id);

            if (object && object.updateChunk) {
                object.updateChunk(attributes);
                refreshAfterEdit();
            }
        };

        Object.values(world.ObjectsListJson).filter(names).forEach((json) => update(json.id));

        // a group on its way was made of the chunk as it was
        inFlight.forEach((request) => {
            if (names(request.json)) {
                request.loading.then(() => update(request.id), () => null);
            }
        });
    };

    /**
     * Remove object from current world
     * @memberof K3D.Core
     * @param {String} id
     */
    self.removeObject = function (id) {
        supersedeLoads(id);
        removeObjectFromScene(id);
        delete world.ObjectsListJson[id];
        drawingOrder.delete(id);

        if (id === self.parameters.colorbarObjectId) {
            self.setColorMapLegend(-1);
        }

        if (id === self.parameters.sliceViewerObjectId) {
            self.setSliceViewer(Object.values(world.ObjectsListJson).find((json) => json.type === 'VolumeSlice') || -1);
        }

        dispatch(self.events.OBJECT_REMOVED, id);
        self.refreshAfterObjectsChange(false);

        return Promise.resolve(true);
    };

    /**
     * A convenient shortcut for doing K3D.Loader(K3DInstance, json);
     * @memberof K3D.Core
     * @public
     * @param {Object} json K3D-JSON object
     * @throws {Error} If Loader fails
     */
    self.load = function (json) {
        return startLoad(json.objects, null, { isNew: true }).then((objects) => {
            objects.forEach((object) => {
                if (!object || !register(object)) { return; }

                // here and not in the panel, which does not exist with the menu off
                if (object.json.type === 'VolumeSlice' && self.parameters.sliceViewerObjectId === -1) {
                    self.setSliceViewer(object.json);
                }

                objectsGUIProvider.update(self, object.json, GUI.objects, null);

                // a mask that arrives after the slices were set is sectioned with the next frame
                if (world.controls.reslice
                    && self.parameters.sliceViewerMaskObjectIds.indexOf(object.json.id) !== -1) {
                    world.controls.reslice();
                }

                if ((self.parameters.colorbarObjectId === -1 && hasColorRange(object.json))
                    || self.parameters.colorbarObjectId === object.json.id) { // auto
                    self.setColorMapLegend(object.json);
                }
            });

            dispatch(self.events.OBJECT_LOADED);
            self.refreshAfterObjectsChange(false);

            return objects;
        });
    };

    /**
     * Reload object in current world
     * @memberof K3D.Core
     * @param {Object} json
     * @param {Object} changes
     * @param {Bool} timeSeriesReload
     */
    self.reload = function (json, changes, timeSeriesReload) {
        if (json.visible === false) {
            // the edits it overtakes no longer report to the panel
            const overtaken = withPendingChanges(json, changes);

            try {
                removeObjectFromScene(json.id);
            } catch (e) {
                // nothing
            }

            supersedeLoads(json.id);
            world.ObjectsListJson[json.id] = json;

            // the loader path below announces itself and this early return did not, so a renderer
            // holding a scene of its own - cinematic - kept tracing the object it had just lost
            dispatch(self.events.OBJECT_LOADED);

            // the render has to follow the removal: it is the last frame drawn, so rendering
            // first leaves the object on screen until something else triggers a new one
            if (timeSeriesReload !== true) {
                objectsGUIProvider.update(self, json, GUI.objects, overtaken);

                return refreshAfterEdit(changes).then(() => true);
            }

            return Promise.resolve(true);
        }

        changes = withPendingChanges(json, changes);

        // read before the load: a create puts its object in the registry on its own
        const shown = world.ObjectsById[json.id];

        return startLoad([json], changes, { atSetTime: timeSeriesReload === true }).then((objects) => {
            // an update in place keeps the instance, so what a renderer cached from it holds
            let rebuilt = false;

            // something newer is on screen already, and reports for itself
            if (objects.some((object) => object && !isCurrent(object.request))) {
                return objects;
            }

            objects.forEach((object) => {
                if (!object) { // Loader could not create it; already reported
                    rebuilt = true;

                    return;
                }

                if (shown !== object.obj) {
                    rebuilt = true;
                }

                register(object);

                // here and not in the panel, which does not exist with the menu off
                if (object.json.type === 'VolumeSlice' && self.parameters.sliceViewerObjectId === -1) {
                    self.setSliceViewer(object.json);
                }

                if (timeSeriesReload !== true) {
                    objectsGUIProvider.update(self, object.json, GUI.objects, changes);
                }

                if ((self.parameters.colorbarObjectId === -1 && hasColorRange(object.json))
                    || self.parameters.colorbarObjectId === object.json.id) { // auto
                    self.setColorMapLegend(object.json);
                }
            });

            // no payload means "assume everything changed"
            const loaded = (!rebuilt && changes && typeof changes === 'object')
                ? { id: json.id, keys: Object.keys(changes) }
                : null;

            dispatch(self.events.OBJECT_LOADED, loaded);

            if (timeSeriesReload !== true) {
                return refreshAfterEdit(changes).then(() => objects);
            }

            return objects;
        });
    };

    return { removeObjectFromScene };
};
