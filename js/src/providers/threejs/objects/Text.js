const THREE = require('three');
const Fn = require('../helpers/Fn');
const Labels = require('../helpers/Labels');

const { areAllChangesResolve } = Fn;

/**
 * Loader strategy to handle LaTex object
 * @method DOM
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @param {K3D}
 * @return {Object} 3D object ready to render
 */
module.exports = {
    create(config, K3D, axesHelper) {
        config.visible = typeof (config.visible) !== 'undefined' ? config.visible : true;
        config.color = typeof (config.color) !== 'undefined' ? config.color : 0;
        config.text = typeof (config.text) !== 'undefined' ? config.text : '\\KaTeX';

        const { text } = config;
        const referencePoint = config.reference_point || 'lb';
        const { position } = config;
        const object = new THREE.Object3D();
        const world = K3D.getWorld();

        if (position.data) {
            object.positions = position.data;
        } else {
            object.positions = position;
        }

        object.text = text;

        const domElements = Labels.createElements(config, text, object.positions.length / 3, world);

        Fn.applyModelMatrix(object, config.model_matrix);

        function render() {
            const shown = Labels.isShown(object, world);

            Labels.show(domElements, shown);

            if (!shown) {
                return;
            }

            Labels.refreshBoxes(domElements, config, world);

            domElements.forEach((domElement, index) => {
                let coord;
                let x;
                let y;

                if (axesHelper) {
                    coord = toScreenPosition(
                        object,
                        index,
                        {
                            width: axesHelper.width,
                            height: axesHelper.height,
                            offsetX: world.width - axesHelper.width,
                            offsetY: world.height - axesHelper.height,
                        },
                        axesHelper.camera,
                    );
                } else {
                    coord = toScreenPosition(
                        object,
                        index,
                        {
                            width: world.width,
                            height: world.height,
                            offsetX: 0,
                            offsetY: 0,
                        },
                        world.camera,
                    );
                }

                switch (referencePoint[0]) {
                    case 'l':
                        x = `${coord.x}px`;
                        break;
                    case 'c':
                        x = `calc(${coord.x}px - 50%)`;
                        break;
                    case 'r':
                        x = `calc(${coord.x}px - 100%)`;
                        break;
                    default:
                        break;
                }

                switch (referencePoint[1]) {
                    case 't':
                        y = `${coord.y}px`;
                        break;
                    case 'c':
                        y = `calc(${coord.y}px - 50%)`;
                        break;
                    case 'b':
                        y = `calc(${coord.y}px - 100%)`;
                        break;
                    default:
                        break;
                }

                domElement.style.transform = `translate(${x},${y})`;
                domElement.style.zIndex = config.on_top ? 16777271 - Math.round(coord.z * 1e6) : '15';
            });
        }

        const listenersId = K3D.on(K3D.events.BEFORE_RENDER, render);
        object.domElements = domElements;

        object.onRemove = function () {
            Labels.removeElements(domElements);
            K3D.off(K3D.events.BEFORE_RENDER, listenersId);
        };

        object.hide = function () {
            object.visible = false;
            Labels.show(domElements, false);
        };

        object.show = function () {
            object.visible = true;
            Labels.show(domElements, true);
        };

        object.boundingBox = new THREE.Box3().setFromArray(object.positions);

        // the loader only sets K3DObject.visible, and these elements live outside the scene
        if (config.visible === false) {
            object.hide();
        } else {
            object.show();
        }

        return Promise.resolve(object);
    },
    update(config, changes, obj) {
        const resolvedChanges = {};

        if (!Labels.sameCount(changes, obj, 3)) {
            return false;
        }

        Labels.updateText(config, changes, resolvedChanges, obj);

        if (typeof (changes.position) !== 'undefined' && !changes.position.timeSeries) {
            obj.positions = changes.position.data || changes.position;

            resolvedChanges.position = null;
        }

        if (areAllChangesResolve(changes, resolvedChanges)) {
            return Promise.resolve({ json: config, obj });
        }
        return false;
    },
};

function toScreenPosition(obj, index, viewport, camera) {
    const vector = new THREE.Vector3();
    const widthHalf = 0.5 * viewport.width;
    const heightHalf = 0.5 * viewport.height;

    vector.fromArray(obj.positions, index * 3);
    vector.applyMatrix4(obj.matrixWorld);

    if (camera.frustum && !camera.frustum.containsPoint(vector)) {
        return {
            x: -1000,
            y: -1000,
            z: -1000,
        };
    }

    vector.project(camera);

    vector.x = (vector.x + 1) * widthHalf + viewport.offsetX;
    vector.y = (-vector.y + 1) * heightHalf + viewport.offsetY;

    return {
        x: Math.round(vector.x),
        y: Math.round(vector.y),
        // nearer is smaller, as the on_top stacking expects, under a reversed projection too
        z: camera.reversedDepth === true ? 1 - vector.z : vector.z,
    };
}
