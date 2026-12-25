const _ = require('../../lodash');
const { getColorLegend, hasColorRange } = require('../lib/colorMapLegend');
const objectsGUIProvider = require('../lib/objectsGUIprovider');

/**
 * Tools laid over the scene: the slice viewer, the colour legend, voxel painting.
 * @memberof K3D.Core
 * @param {Object} self the K3D instance the methods are added to
 * @param {Object} context what the constructor shares with its parts
 */
module.exports = function toolsApi(self, context) {
    const { world, GUI, changeParameters } = context;

    self.setSliceViewerMaskObjects = function (objectIds) {
        objectIds = _.cloneDeep(objectIds);
        self.parameters.sliceViewerMaskObjectIds.length = 0;

        objectIds.forEach((o) => {
            self.parameters.sliceViewerMaskObjectIds.push(o);
        });

        if (world.controls.masks) {
            world.controls.masks.release(objectIds);
        }

        Object.keys(world.ObjectsListJson).forEach((id) => {
            const flag = self.parameters.sliceViewerMaskObjectIds.indexOf(parseInt(id, 10)) !== -1;

            world.ObjectsListJson[id].volumeSliceMask = flag;

            objectsGUIProvider.update(self, world.ObjectsListJson[id], GUI.objects, {
                volumeSliceMask: flag,
            });
        });

        changeParameters('slice_viewer_mask_object_ids', self.parameters.sliceViewerMaskObjectIds);

        if (world.controls.reslice) {
            world.controls.reslice();
        }

        world.controls.update();
        self.render();
    };

    self.setColorbarScientific = function (flag) {
        self.parameters.colorbarScientific = flag;

        // the legend is cached on the object and its range, and the tick format is neither, so
        // without dropping the cache the new setting waited for something else to rebuild it
        if (self.lastColorMap) {
            self.lastColorMap.objectId = null;
        }

        self.setColorMapLegend(self.parameters.colorbarObjectId);
        self.render();
    };

    self.setSliceViewerDirection = function (direction) {
        self.parameters.sliceViewerDirection = direction;

        // the mask is clipped along the old axis until the controls recompute the plane
        if (world.controls.reslice) {
            world.controls.reslice();
        }

        world.controls.update();
        self.render();
    };

    self.setSliceViewer = function (v) {
        const newValue = v.id || v;

        if (self.parameters.sliceViewerObjectId !== newValue) {
            self.parameters.sliceViewerObjectId = newValue;
            changeParameters('slice_viewer_object_id', self.parameters.sliceViewerObjectId);

            Object.keys(world.ObjectsListJson).forEach((id) => {
                if (world.ObjectsListJson[id].sliceViewer) {
                    world.ObjectsListJson[id].sliceViewer = false;
                }
            });

            if (newValue > 0 && typeof (world.ObjectsListJson[newValue]) !== 'undefined') {
                world.ObjectsListJson[newValue].sliceViewer = true;
            }

            if (GUI.objects) {
                Object.keys(GUI.objects.folders).forEach((k) => {
                    GUI.objects.folders[k].controllers.forEach((controller) => {
                        if (controller.property === 'sliceViewer') {
                            controller.updateDisplay();
                        }
                    });
                });
            }

            world.controls.update();
            self.render();
        }
    };

    self.setColorMapLegend = function (v) {
        if (v === -1) { // auto
            v = Object.values(world.ObjectsListJson).find(hasColorRange) || v;
        }

        const newValue = v.id || v;

        if (self.parameters.colorbarObjectId !== newValue) {
            self.parameters.colorbarObjectId = newValue;
            changeParameters('colorbar_object_id', self.parameters.colorbarObjectId);

            Object.keys(world.ObjectsListJson).forEach((id) => {
                if (world.ObjectsListJson[id].colorLegend) {
                    world.ObjectsListJson[id].colorLegend = false;
                }
            });

            if (newValue > 0 && typeof (world.ObjectsListJson[newValue]) !== 'undefined') {
                world.ObjectsListJson[newValue].colorLegend = true;
            }

            if (GUI.objects) {
                Object.keys(GUI.objects.folders).forEach((k) => {
                    GUI.objects.folders[k].controllers.forEach((controller) => {
                        if (controller.property === 'colorLegend') {
                            controller.updateDisplay();
                        }
                    });
                });
            }
        }

        getColorLegend(self, world.ObjectsListJson[self.parameters.colorbarObjectId] || v);
    };

    /**
     * Set voxelPaintColor of K3D
     * @memberof K3D.Core
     * @param {Number} color
     */
    self.setVoxelPaint = function (color) {
        self.parameters.voxelPaintColor = color;

        if (GUI.controls) {
            GUI.controls.controllers.forEach((controller) => {
                if (controller.property === 'voxelPaintColor') {
                    controller.updateDisplay();
                }
            });
        }
    };
};
