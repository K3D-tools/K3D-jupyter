const THREE = require('three');
const { areAllChangesResolve } = require('../helpers/Fn');
const Labels = require('../helpers/Labels');

/**
 * Loader strategy to handle LaTex object
 * @method DOM
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @param {K3D}
 * @return {Object} 3D object ready to render
 */
module.exports = {
    create(config, K3D) {
        config.visible = typeof (config.visible) !== 'undefined' ? config.visible : true;
        config.color = typeof (config.color) !== 'undefined' ? config.color : 0;

        const text = typeof (config.text) !== 'undefined' ? config.text : '\\KaTeX';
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

        const domElements = Labels.createElements(config, text, object.positions.length / 2, world);

        function render() {
            const shown = Labels.isShown(object, world);

            Labels.show(domElements, shown);

            if (!shown) {
                return;
            }

            Labels.refreshBoxes(domElements, config, world);

            domElements.forEach((domElement, index) => {
                let x;
                let y;
                const coord = {
                    x: object.positions[index * 2] * world.width,
                    y: object.positions[index * 2 + 1] * world.height,
                };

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
                domElement.style.zIndex = 16777271;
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

        // the loader only sets K3DObject.visible, and these elements live outside the scene
        if (config.visible === false) {
            object.hide();
        }

        return Promise.resolve(object);
    },

    update(config, changes, obj) {
        const resolvedChanges = {};

        if (!Labels.sameCount(changes, obj, 2)) {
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
