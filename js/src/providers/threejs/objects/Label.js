const THREE = require('three');
const Fn = require('../helpers/Fn');
const Labels = require('../helpers/Labels');

const { areAllChangesResolve } = Fn;

// the labels of a plot, laid out one after another: in the order they were added, not rebuilt
const drawings = new WeakMap();

function drawInOrder(K3D, object, draw) {
    if (!drawings.has(K3D)) {
        const labels = new Map();
        const place = ([{ k3dOrder }]) => k3dOrder || Number.MAX_SAFE_INTEGER;

        drawings.set(K3D, {
            labels,
            listener: K3D.on(K3D.events.BEFORE_RENDER, () => {
                Array.from(labels).sort((a, b) => place(a) - place(b)).forEach(([, drawLabel]) => drawLabel());
            }),
        });
    }

    const { labels, listener } = drawings.get(K3D);

    labels.set(object, draw);

    return () => {
        labels.delete(object);

        if (labels.size === 0) {
            K3D.off(K3D.events.BEFORE_RENDER, listener);
            drawings.delete(K3D);
        }
    };
}

/**
 * Loader strategy to handle Label object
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

        const geometry = new THREE.BufferGeometry();
        const material = new THREE.MeshBasicMaterial({
            color: config.color,
        });
        const text = typeof (config.text) !== 'undefined' ? config.text : '\\KaTeX';
        const maxLength = typeof (config.max_length) !== 'undefined' ? config.max_length : 1.0;
        const { position } = config;
        const object = new THREE.LineSegments(geometry, material);
        const world = K3D.getWorld();
        let i;

        if (position.data) {
            object.positions = position.data;
        } else {
            object.positions = position;
        }

        const domElements = Labels.createElements(config, text, object.positions.length / 3, world);

        Fn.applyModelMatrix(object, config.model_matrix);

        object.frustumCulled = false;

        const positions = new Float32Array(object.positions.length * 2);

        for (i = 0; i < object.positions.length; i += 3) {
            positions[i * 2] = object.positions[i];
            positions[i * 2 + 1] = object.positions[i + 1];
            positions[i * 2 + 2] = object.positions[i + 2];
            positions[i * 2 + 3] = object.positions[i];
            positions[i * 2 + 4] = object.positions[i + 1];
            positions[i * 2 + 5] = object.positions[i + 2];
        }

        object.positions = positions;
        object.geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
        object.geometry.computeBoundingSphere();
        Fn.computeFiniteBounds(object.geometry);

        function render() {
            // the loader only sets K3DObject.visible, and these elements live outside the scene
            if (!Labels.isShown(object, world)) {
                Labels.show(domElements, false);

                return;
            }

            const toLocal = new THREE.Matrix4().copy(object.matrixWorld).invert();

            const viewport = Labels.sceneViewport(world, K3D);

            Labels.refreshBoxes(domElements, config, world);

            domElements.forEach((domElement, index) => {
                let x;
                let y;
                let v;
                let referencePoint;
                const widthHalf = 0.5 * world.width;
                const heightHalf = 0.5 * world.height;

                const coord = toScreenPosition(object, index, world.camera, viewport);

                if (!coord.out) {
                    domElement.style.display = 'block';

                    if (config.mode === 'dynamic') {
                        let fi = Math.atan2(coord.y - heightHalf, coord.x - widthHalf);
                        let dist;
                        let fiIsOK;
                        const minDistance = 150;
                        const maxIteration = 360;
                        let iteration = 0;

                        do {
                            dist = Math.sqrt((coord.x - widthHalf) * (coord.x - widthHalf)
                                + (coord.y - heightHalf) * (coord.y - heightHalf));

                            const r = 0.98;

                            x = coord.x + Math.cos(fi) * Math.min(
                                widthHalf * r - dist,
                                Math.min(widthHalf, heightHalf) * maxLength,
                            );
                            y = coord.y + Math.sin(fi) * Math.min(
                                heightHalf * r - dist,
                                Math.min(widthHalf, heightHalf) * maxLength,
                            );

                            fiIsOK = K3D.labels.every((point) => Math.sqrt((x - point.coord.x) * (x - point.coord.x)
                                    + (y - point.coord.y) * (y - point.coord.y)) > minDistance);

                            if (!fiIsOK) {
                                fi += (Math.PI / 180.0) * 0.25;
                            }

                            iteration++;
                        }
                        while (!fiIsOK && iteration < maxIteration);

                        coord.x = x;
                        coord.y = y;

                        if (fi >= -Math.PI / 4.0 && fi < Math.PI / 4.0) {
                            referencePoint = 'lc';
                            coord.x -= domElement.offsetWidth;
                        }

                        if (fi >= Math.PI / 4.0 && fi < Math.PI * 0.75) {
                            referencePoint = 'ct';
                            coord.x -= domElement.offsetWidth / 2.0;
                            coord.y -= domElement.offsetHeight;
                        }

                        if (fi >= Math.PI * 0.75 || fi < -Math.PI * 0.75) {
                            referencePoint = 'rc';
                            coord.x += domElement.offsetWidth;
                        }

                        if (fi >= -Math.PI * 0.75 && fi < -Math.PI / 4.0) {
                            referencePoint = 'cb';
                            coord.x -= domElement.offsetWidth / 2.0;
                            coord.y += domElement.offsetHeight;
                        }
                    }

                    if (config.mode === 'local') {
                        referencePoint = 'cb';

                        coord.y -= 0.25 * maxLength * world.height;
                    }

                    if (config.mode === 'side') {
                        referencePoint = 'rc';

                        y = K3D.labels.reduce((prev, val) => {
                            if (val.mode === 'side') {
                                return prev + val.domElement.offsetHeight + 10;
                            }
                            return prev;
                        }, 0);

                        coord.x = domElement.offsetWidth + 10;
                        coord.y = 10 + y + domElement.offsetHeight / 2.0;
                    }

                    switch (referencePoint[0]) {
                        case 'l':
                            x = `${Math.round(coord.x)}px`;
                            break;
                        case 'c':
                            x = `calc(${Math.round(coord.x)}px - 50%)`;
                            break;
                        case 'r':
                            x = `calc(${Math.round(coord.x)}px - 100%)`;
                            break;
                        default:
                            break;
                    }

                    switch (referencePoint[1]) {
                        case 't':
                            y = `${Math.round(coord.y)}px`;
                            break;
                        case 'c':
                            y = `calc(${Math.round(coord.y)}px - 50%)`;
                            break;
                        case 'b':
                            y = `calc(${Math.round(coord.y)}px - 100%)`;
                            break;
                        default:
                            break;
                    }

                    v = new THREE.Vector3(
                        ((coord.x - viewport.offsetX) / viewport.width - 0.5) * 2.0,
                        -((coord.y - viewport.offsetY) / viewport.height - 0.5) * 2.0,
                        coord.z,
                    );
                    // the leader ends at a point of the world, its vertices are the object's
                    v.unproject(world.camera).applyMatrix4(toLocal);

                    object.positions.set([v.x, v.y, v.z], index * 6 + 3);

                    domElement.style.transform = `translate(${x},${y})`;
                    domElement.style.zIndex = config.on_top ? '1500' : '15';

                    K3D.labels.push({
                        mode: config.mode,
                        coord,
                        domElement,
                    });
                } else {
                    domElement.style.display = 'none';
                    // no text, no leader: it ends where it starts
                    object.positions.copyWithin(index * 6 + 3, index * 6, index * 6 + 3);
                }
            });

            object.geometry.attributes.position.array.set(object.positions);
            object.geometry.attributes.position.needsUpdate = true;
        }

        const stopDrawing = drawInOrder(K3D, object, render);
        object.domElements = domElements;

        object.onRemove = function () {
            K3D.labels = K3D.labels.filter((value) => !domElements.includes(value.domElement));
            Labels.removeElements(domElements);
            stopDrawing();
        };

        render();

        return Promise.resolve(object);
    },

    update(config, changes, obj) {
        const resolvedChanges = {};

        if (!Labels.sameCount(changes, obj, 3)) {
            return false;
        }

        Labels.updateText(config, changes, resolvedChanges, obj);

        if (typeof (changes.position) !== 'undefined' && !changes.position.timeSeries) {
            const newData = changes.position.data || changes.position;

            for (let i = 0; i < newData.length; i += 3) {
                obj.positions[i * 2] = newData[i];
                obj.positions[i * 2 + 1] = newData[i + 1];
                obj.positions[i * 2 + 2] = newData[i + 2];
            }

            Fn.finiteBox(newData, obj.geometry.boundingBox);

            resolvedChanges.position = null;
        }

        if (areAllChangesResolve(changes, resolvedChanges)) {
            return Promise.resolve({
                json: config,
                obj,
            });
        }
        return false;
    },
};

function toScreenPosition(obj, index, camera, viewport) {
    const vector = new THREE.Vector3();

    vector.fromArray(obj.positions, index * 6);
    vector.applyMatrix4(obj.matrixWorld);

    // a position that is not a number is nowhere, as in the rest of the scene
    if (!Number.isFinite(vector.x + vector.y + vector.z)
        || (camera.frustum && !camera.frustum.containsPoint(vector))) {
        return {
            x: -10000,
            y: -10000,
            z: -10000,
            out: true,
        };
    }

    vector.project(camera);

    vector.x = (vector.x + 1) * 0.5 * viewport.width + viewport.offsetX;
    vector.y = (-vector.y + 1) * 0.5 * viewport.height + viewport.offsetY;

    return {
        x: vector.x,
        y: vector.y,
        z: vector.z,
    };
}
