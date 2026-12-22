const THREE = require('three');
const { TransformControls } = require('three/examples/jsm/controls/TransformControls.js');
const { viewModes } = require('../../../core/lib/viewMode');

/**
 * Manipulate service initializer for Three.js library
 * @memberof K3D.Providers.ThreeJS.Initializers
 */
module.exports = function (K3D) {
    const world = K3D.getWorld();
    let draggingState = false;

    function applyViewMode(mode) {
        if (mode === viewModes.manipulate) {
            world.K3DObjects.children.forEach((obj) => {
                if (!obj.transformControls && world.ObjectsListJson[obj.K3DIdentifier].model_matrix) {
                    const control = new TransformControls(world.camera, world.renderer.domElement);

                    control.addEventListener('change', () => {
                        world.render();
                    });

                    control.addEventListener('dragging-changed', (event) => {
                        world.controls.enabled = !event.value;

                        if (draggingState === false && event.value) {
                            draggingState = true;

                            world.K3DObjects.children.forEach((o) => {
                                if (o.transformControls && o.transformControls !== event.target) {
                                    o.transformControls.enabled = false;
                                }
                            });
                        }

                        if (draggingState === true && !event.value) {
                            draggingState = false;

                            world.K3DObjects.children.forEach((o) => {
                                if (o.transformControls) {
                                    o.transformControls.enabled = true;
                                }
                            });

                            obj.updateMatrix();

                            // Surface, VectorField and MarchingCubes place their mesh at an
                            // offset of their own and commonUpdate reapplies it on the way
                            // back, so obj.matrix is model_matrix times that offset. Sending it
                            // whole moves the object by the offset on every round trip.
                            const initial = new THREE.Matrix4();

                            if (obj.initialPosition || obj.initialScale) {
                                initial.compose(
                                    obj.initialPosition || new THREE.Vector3(0, 0, 0),
                                    new THREE.Quaternion(),
                                    obj.initialScale || new THREE.Vector3(1, 1, 1),
                                );
                            }

                            const modelMatrix = obj.matrix.clone().multiply(initial.invert());

                            K3D.dispatch(K3D.events.OBJECT_CHANGE, {
                                id: obj.K3DIdentifier,
                                key: 'model_matrix',
                                value: {
                                    // model_matrix travels row-major, Matrix4.elements is column-major
                                    data: new Float32Array(modelMatrix.transpose().elements),
                                    shape: [4, 4],
                                },
                            });
                        }
                    });
                    control.setMode(K3D.parameters.manipulateMode);
                    // the control is not an object since three r169; its gizmo is
                    world.scene.add(control.getHelper());

                    control.attach(obj);
                    obj.transformControls = control;
                }
            });
        } else {
            world.K3DObjects.children.forEach((obj) => {
                if (obj.transformControls) {
                    obj.transformControls.detach();
                    world.scene.remove(obj.transformControls.getHelper());
                    obj.transformControls.dispose();
                    delete obj.transformControls;
                }
            });
        }
    }

    K3D.on(K3D.events.VIEW_MODE_CHANGE, applyViewMode);

    // an object loaded after the mode was set - every object, when the mode came from the
    // constructor - would otherwise never get a handle
    K3D.on(K3D.events.OBJECT_LOADED, () => applyViewMode(K3D.parameters.viewMode));

    K3D.on(K3D.events.MANIPULATE_MODE_CHANGE, (manipulateMode) => {
        world.K3DObjects.children.forEach((obj) => {
            if (obj.transformControls) {
                if (['translate', 'rotate', 'scale'].indexOf(manipulateMode) !== -1) {
                    obj.transformControls.setMode(manipulateMode);
                }
            }
        });
    });
};
