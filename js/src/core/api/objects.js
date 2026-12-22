const loader = require('../lib/Loader');
const objectsGUIProvider = require('../lib/objectsGUIprovider');
const timeSeries = require('../lib/timeSeries');

/**
 * Objects of the plot: loading, updating in place, removing.
 * @memberof K3D.Core
 * @param {Object} self the K3D instance the methods are added to
 * @param {Object} context what the constructor shares with its parts
 */
module.exports = function objectsApi(self, context) {
    const { world, GUI, dispatch } = context;

    let objectIndex = 1;

    // ids removed while a load was still resolving; the loader finishes on image.onload and
    // would otherwise put the object back after the removal
    const removedWhileLoading = new Set();
    let pendingLoads = 0;

    function removeObjectFromScene(id) {
        let object = self.Provider.Helpers.getObjectById(world, id);
        if (object) {
            world.K3DObjects.remove(object);
            delete world.ObjectsById[id];

            if (object.onRemove) {
                object.onRemove();
            }

            // Deleting an object in manipulate mode would otherwise leave its gizmo in the scene.
            if (object.transformControls) {
                object.transformControls.detach();
                world.scene.remove(object.transformControls.getHelper());
                object.transformControls.dispose();
                delete object.transformControls;
            }

            // Voxels, vectors and labels nest their meshes in a group, which carries no geometry
            // or material of its own, so disposing only the top level released nothing for them.
            object.traverse((node) => {
                // every Sprite draws one geometry three keeps for all of them: disposed, the
                // WebGPU backend destroys its buffers under the sprites still on screen
                if (node.geometry && !node.isSprite) {
                    node.geometry.dispose();
                }

                if (node.material) {
                    [].concat(node.material).forEach((material) => {
                        if (material.map) {
                            material.map.dispose();
                        }

                        material.dispose();
                    });
                }
            });

            if (object.mesh) {
                object.mesh.dispose();
            }

            object = undefined;
        }
    }

    self.refreshAfterObjectsChange = function (isUpdate, force) {
        if (self.parameters.renderOnChange || force) {
            if (!isUpdate) {
                self.getWorld().setCameraToFitScene();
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
        try {
            removeObjectFromScene(object.id);
        } catch (e) {
            // nothing
        }

        // skip non-webgl objects
        if (object.type !== 'Text' && object.type !== 'Text2d') {
            world.K3DObjects.add(K3DObject);
        }

        // registered here, at add time - not only in reload's .then. Two overlapping
        // creates for the same id (GUI change + model echo) must see each other, or the
        // earlier instance stays in the scene as an unremovable orphan
        if (typeof (object.id) !== 'undefined') {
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
     * Remove object from current world
     * @memberof K3D.Core
     * @param {String} id
     */
    self.removeObject = function (id) {
        if (pendingLoads > 0) {
            removedWhileLoading.add(id);
        }

        removeObjectFromScene(id);
        delete world.ObjectsListJson[id];

        if (id === self.parameters.colorbarObjectId) {
            self.setColorMapLegend(-1);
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
        pendingLoads += 1;

        return loader(self, json).then((objects) => {
            objects.forEach((object) => {
                if (!object) { return; }

                // a texture resolves on image.onload, and a removal that arrived meanwhile
                // would otherwise be undone here - the object goes back into the registry and
                // stays in the scene with nothing left to remove it
                if (removedWhileLoading.has(object.json.id)) {
                    removeObjectFromScene(object.json.id);

                    return;
                }

                objectsGUIProvider.update(self, object.json, GUI.objects, null);

                world.ObjectsListJson[object.json.id] = object.json;

                // a concurrent create may have evicted this instance already - never
                // point the registry back at a disposed object
                if (!world.ObjectsById[object.json.id] || world.ObjectsById[object.json.id] === object.obj) {
                    world.ObjectsById[object.json.id] = object.obj;
                }

                if ((self.parameters.colorbarObjectId === -1
                        && object.json.color_range
                        && object.json.color_range.length === 2)
                    || self.parameters.colorbarObjectId === object.json.id) { // auto
                    self.setColorMapLegend(object.json);
                }
            });

            dispatch(self.events.OBJECT_LOADED);
            self.refreshAfterObjectsChange(false);

            return objects;
        }).finally(() => {
            pendingLoads -= 1;

            if (pendingLoads === 0) {
                removedWhileLoading.clear();
            }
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
            try {
                removeObjectFromScene(json.id);
            } catch (e) {
                // nothing
            }

            // the loader path below announces itself and this early return did not, so a renderer
            // holding a scene of its own - cinematic - kept tracing the object it had just lost
            dispatch(self.events.OBJECT_LOADED);

            // the render has to follow the removal: it is the last frame drawn, so rendering
            // first leaves the object on screen until something else triggers a new one
            if (timeSeriesReload !== true) {
                objectsGUIProvider.update(self, json, GUI.objects, changes);
                self.refreshAfterObjectsChange(true);
            }

            return Promise.resolve(true);
        }

        const data = { objects: [json] };

        if (changes !== null) {
            data.changes = [changes];
        }

        return loader(self, data).then((objects) => {
            // an update in place keeps the instance, so what a renderer cached from it holds
            let rebuilt = false;

            objects.forEach((object) => {
                if (!object) { // Loader could not create it; already reported
                    rebuilt = true;

                    return;
                }

                if (world.ObjectsById[object.json.id] !== object.obj) {
                    rebuilt = true;
                }

                if (timeSeriesReload !== true) {
                    objectsGUIProvider.update(self, object.json, GUI.objects, changes);
                }

                world.ObjectsListJson[object.json.id] = object.json;

                // same eviction rule as in load: a newer create wins the registry
                if (!world.ObjectsById[object.json.id] || world.ObjectsById[object.json.id] === object.obj) {
                    world.ObjectsById[object.json.id] = object.obj;
                }

                if ((self.parameters.colorbarObjectId === -1
                        && object.json.color_range
                        && object.json.color_range.length === 2)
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
                self.refreshAfterObjectsChange(true);
            }

            return objects;
        });
    };

    return { removeObjectFromScene };
};
