const THREE = require('three');

// [a, b, c, d] per plane, out of nested lists or of an array sent as {data, shape}; none for a series
function planeList(value) {
    if (!value || !value.data) {
        return Array.isArray(value) ? value : [];
    }

    return Array.from({ length: Math.floor(value.data.length / 4) }, (v, i) => (
        Array.from(value.data.slice(i * 4, i * 4 + 4))));
}

function init(K3D, gui, planes, prefix, dispatch) {
    // a new list each time: whoever holds the previous one compares them to see the change
    function listPlanes() {
        return Object.keys(gui[prefix].map).filter((key) => key !== 'addNew').map((key) => {
            const data = gui[prefix].map[key].obj;

            return [data.x, data.y, data.z, data.constant];
        });
    }

    function change(render) {
        dispatch(listPlanes());

        if (render) {
            K3D.render();
        }
    }

    function refresh(current, render) {
        const { camera } = K3D.getWorld();
        camera.updateMatrixWorld();
        // the near plane in the camera's own clip space: z = -1 lies behind a reversed camera
        let near = camera.coordinateSystem === THREE.WebGPUCoordinateSystem ? 0 : -1;

        if (camera.reversedDepth === true) {
            near = 1;
        }

        const plane = new THREE.Plane().setFromCoplanarPoints(
            new THREE.Vector3(-1, -1, near).unproject(camera),
            new THREE.Vector3(1, 1, near).unproject(camera),
            new THREE.Vector3(1, -1, near).unproject(camera),
        );

        plane.constant -= current.obj.camDist;

        current.obj.x = plane.normal.x;
        current.obj.y = plane.normal.y;
        current.obj.z = plane.normal.z;
        current.obj.constant = plane.constant;

        current.folder.controllers.forEach((controller) => {
            controller.updateDisplay();
        });

        change(render);
    }

    function stopFollowing(current) {
        if (current.eventId) {
            K3D.off(K3D.events.CAMERA_CHANGE, current.eventId);
            current.eventId = null;
        }
    }

    if (typeof (gui[prefix]) === 'undefined') {
        gui[prefix] = {};
    }

    if (typeof (gui[prefix].count) === 'undefined') {
        gui[prefix].count = 1;
    }

    if (typeof (gui[prefix].map) === 'undefined') {
        gui[prefix].map = {};

        gui[prefix].map.addNew = gui.add({
            addPlane() {
                init(K3D, gui, listPlanes().concat([[1, 0, 0, 0]]), prefix, dispatch);
                change(true);
            },
        }, 'addPlane').name('Add new');
    }

    let index = 0;
    // not sorted: number keys come in their order already, and as texts 10 would come before 2
    Object.keys(gui[prefix].map).forEach((key) => {
        if (key !== 'addNew') {
            if (parseInt(key, 10) !== index) {
                gui[prefix].map[index] = gui[prefix].map[key];
                delete gui[prefix].map[key];
            }
            index += 1;
        }
    });

    // after the renumbering: a plane deleted in the panel leaves a gap in the keys
    while (planes.length < Object.keys(gui[prefix].map).length - 1) {
        const i = Object.keys(gui[prefix].map).length - 1;
        const controllers = gui[prefix].map[i - 1].folder.controllers;

        controllers[controllers.length - 1].object.delete(true);
    }

    planes.forEach(function (plane, i) {
        if (typeof (gui[prefix].map[i]) === 'undefined') {
            const current = {
                folder: gui.addFolder(`Plane #${gui[prefix].count++}`),
                obj: {
                    x: plane[0],
                    y: plane[1],
                    z: plane[2],
                    camDist: K3D.getWorld().camera.near * 5000.0,
                    constant: plane[3],
                },
            };

            const { destroy } = current.folder;

            // with the whole menu too, which destroys its folders
            current.folder.destroy = () => {
                stopFollowing(current);
                destroy.call(current.folder);
            };

            gui[prefix].map[i] = current;

            current.folder.add(current.obj, 'x').step(0.001).onChange(change.bind(this, true));
            current.folder.add(current.obj, 'y').step(0.001).onChange(change.bind(this, true));
            current.folder.add(current.obj, 'z').step(0.001).onChange(change.bind(this, true));
            current.folder.add(current.obj, 'constant').step(0.001).onChange(change.bind(this, true));
            current.folder.add({
                fromCamera() {
                    if (current.eventId) {
                        current.folder.controllers[4].name('From camera [start]');
                        stopFollowing(current);
                    } else {
                        current.folder.controllers[4].name('From camera [stop]');
                        current.eventId = K3D.on(K3D.events.CAMERA_CHANGE, refresh.bind(this, current));
                        refresh(current, true);
                    }
                },
            }, 'fromCamera').name('From camera [start]');
            current.folder.add(current.obj, 'camDist').name('Distance').onChange(() => {
                if (current.eventId) {
                    refresh(current, true);
                }
            });

            current.folder.controllers[4].domElement.previousSibling.style.width = '100%';

            current.folder.add({
                delete(withoutFireChange) {
                    Object.keys(gui[prefix].map).forEach((key) => {
                        if (current.obj === gui[prefix].map[key].obj) {
                            const { folder } = gui[prefix].map[key];

                            folder.destroy();

                            delete gui[prefix].map[key];
                        }
                    });

                    if (!withoutFireChange) {
                        change(true);
                    }
                },
            }, 'delete').name('Delete');
        } else {
            gui[prefix].map[i].obj.x = plane[0];
            gui[prefix].map[i].obj.y = plane[1];
            gui[prefix].map[i].obj.z = plane[2];
            gui[prefix].map[i].obj.constant = plane[3];

            gui[prefix].map[i].folder.controllers.forEach((controller) => {
                controller.updateDisplay();
            });
        }
    });
}

module.exports = {
    init,
    planeList,
};
