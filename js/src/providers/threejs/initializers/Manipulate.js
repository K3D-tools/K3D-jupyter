const THREE = require('three');
const { TransformControls } = require('three/examples/jsm/controls/TransformControls.js');
const { viewModes } = require('../../../core/lib/viewMode');
const { changeParameter } = require('../../../core/lib/objectsGUIprovider');

/**
 * Manipulate service initializer for Three.js library
 * @memberof K3D.Providers.ThreeJS.Initializers
 */
module.exports = function (K3D) {
    const world = K3D.getWorld();
    let dragged = null;

    function startDragging(control) {
        dragged = control;
        world.controls.enabled = false;

        world.K3DObjects.children.forEach((o) => {
            if (o.transformControls && o.transformControls !== control) {
                o.transformControls.enabled = false;
            }
        });
    }

    function stopDragging() {
        dragged = null;
        world.controls.enabled = true;

        world.K3DObjects.children.forEach((o) => {
            if (o.transformControls) {
                o.transformControls.enabled = true;
            }
        });
    }

    world.removeGizmo = function (obj) {
        const control = obj.transformControls;

        // rebuilt or removed under the cursor: its end of the drag would never come
        if (dragged === control) {
            stopDragging();
        }

        control.detach();
        world.scene.remove(control.getHelper());
        control.dispose();
        delete obj.transformControls;
    };

    function applyViewMode(mode) {
        if (mode === viewModes.manipulate) {
            world.K3DObjects.children.forEach((obj) => {
                // in the scene, but registered only when its load ends: that calls here again
                const json = world.ObjectsListJson[obj.K3DIdentifier];

                if (!obj.transformControls && json && json.model_matrix) {
                    const control = new TransformControls(world.camera, world.renderer.domElement);
                    const { uniforms } = obj.material || {};
                    const grabbed = new THREE.Matrix4();

                    control.addEventListener('change', () => {
                        // the march reads the place of its box off these
                        if (dragged === control && uniforms && uniforms.translation) {
                            obj.updateMatrix();
                            obj.matrix.decompose(
                                uniforms.translation.value,
                                uniforms.rotation.value,
                                uniforms.scale.value,
                            );
                        }

                        world.render();
                    });

                    control.addEventListener('dragging-changed', (event) => {
                        if (event.value) {
                            startDragging(event.target);
                            obj.updateMatrix();
                            grabbed.copy(obj.matrix);
                        } else if (dragged === event.target) {
                            stopDragging();

                            obj.updateMatrix();

                            // a click moves nothing, and what it would send replaces a series
                            if (obj.matrix.equals(grabbed)) {
                                return;
                            }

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

                            changeParameter(K3D, world.ObjectsListJson[obj.K3DIdentifier], 'model_matrix', {
                                // model_matrix travels row-major, Matrix4.elements is column-major
                                data: new Float32Array(modelMatrix.transpose().elements),
                                shape: [4, 4],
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
                    world.removeGizmo(obj);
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
