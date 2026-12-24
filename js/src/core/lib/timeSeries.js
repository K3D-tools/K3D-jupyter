const THREE = require('three');
const _ = require('../../lodash');
const { pow10ceil } = require('./helpers/math');
const Float16Array = require('./helpers/float16Array');

// custom_data is free-form metadata: a dict keyed by numbers there is the user's, not a time axis
function isTimeSeries(property, value) {
    return property !== 'custom_data' && Boolean(value) && typeof (value.timeSeries) !== 'undefined';
}

// integers whose fractions mean nothing: counts are rounded, modes and indices keep a keyframe
const COUNTS = ['radial_segments', 'mesh_detail', 'shadow_res', 'shadow_delay'];
const STEPPED = ['indices', 'interpolation'];

function clone(val) {
    if (val !== null && typeof (val) === 'object') {
        if (val.data) {
            return {
                // not slice(): it goes through Symbol.species and drops the Float16Array marker
                data: new val.data.constructor(val.data),
                shape: val.shape,
            };
        }
        return _.cloneDeep(val);
    }

    return val;
}

function getObjectsWithTimeSeriesAndMinMax(K3D, incoming = []) {
    let min = 0.0;
    let max = 0.0;
    const world = K3D.getWorld();
    const objects = [];

    Object.values(world.ObjectsListJson).concat(incoming).forEach((obj) => {
        let hasTimeSeries = false;

        Object.keys(obj).forEach((property) => {
            if (isTimeSeries(property, obj[property])) {
                hasTimeSeries = true;

                Object.keys(obj[property]).forEach((t) => {
                    if (!Number.isNaN(parseFloat(t))) {
                        min = Math.min(min, parseFloat(t));
                        max = Math.max(max, parseFloat(t));
                    }
                });
            }
        });

        if (hasTimeSeries) {
            objects.push(obj);
        }
    });

    Object.keys(K3D.parameters.cameraAnimation).forEach((t) => {
        t = parseFloat(t);
        if (!Number.isNaN(t)) {
            min = Math.min(min, t);
            max = Math.max(max, t);
        }
    });

    return {
        min,
        max,
        objects,
    };
}

function getTimeSeriesTimes(K3D) {
    const times = new Set();
    const world = K3D.getWorld();

    Object.keys(world.ObjectsListJson).forEach((id) => {
        const obj = world.ObjectsListJson[id];

        Object.keys(obj).forEach((property) => {
            if (isTimeSeries(property, obj[property])) {
                Object.keys(obj[property]).forEach((t) => {
                    if (!Number.isNaN(parseFloat(t))) {
                        times.add(parseFloat(t));
                    }
                });
            }
        });
    });

    // The trait defaults to an empty array, whose keys would read as times 0, 1, 2...
    if (!Array.isArray(K3D.parameters.cameraAnimation)) {
        Object.keys(K3D.parameters.cameraAnimation).forEach((t) => {
            if (!Number.isNaN(parseFloat(t))) {
                times.add(parseFloat(t));
            }
        });
    }

    return Array.from(times).sort((a, b) => a - b);
}

function interpolate(a, b, f, property) {
    let i;
    let interpolated;

    if (a === null || b === null || STEPPED.includes(property)) {
        return clone((f > 0.5) ? b : a);
    }

    if (property === 'model_matrix') {
        const matrix = new THREE.Matrix4();
        const translationA = new THREE.Vector3();
        const rotationA = new THREE.Quaternion();
        const scaleA = new THREE.Vector3();
        const translationB = new THREE.Vector3();
        const rotationB = new THREE.Quaternion();
        const scaleB = new THREE.Vector3();

        matrix.set.apply(matrix, a.data);
        matrix.decompose(translationA, rotationA, scaleA);
        matrix.set.apply(matrix, b.data);
        matrix.decompose(translationB, rotationB, scaleB);

        translationA.lerp(translationB, f);
        rotationA.slerp(rotationB, f);
        scaleA.lerp(scaleB, f);

        matrix.compose(translationA, rotationA, scaleA);
        const d = matrix.toArray();

        return {
            data: new Float32Array([
                d[0], d[4], d[8], d[12],
                d[1], d[5], d[9], d[13],
                d[2], d[6], d[10], d[14],
                d[3], d[7], d[11], d[15],
            ]),
            shape: a.shape,
        };
    }

    if (typeof (a) === 'string') {
        return (f > 0.5) ? b : a;
    }

    if (typeof (a) === 'boolean') {
        return (f > 0.5) ? b : a;
    }

    if (_.isNumber(a)) {
        // a packed 0xRRGGBB blended as a number carries bits across the byte boundaries
        if (typeof (property) === 'string' && (/(^|_)color$/.test(property) || property === 'emissive')) {
            const channel = (v, shift) => ((v >> shift) & 255);
            const mix = (shift) => {
                const ca = channel(a, shift);

                return Math.round(ca + f * (channel(b, shift) - ca)) << shift;
            };

            return mix(16) | mix(8) | mix(0);
        }

        const value = a + f * (b - a);

        return COUNTS.includes(property) ? Math.round(value) : value;
    }

    if (a.data) {
        // Frames of different size cannot be blended: the result would hold maxLength values
        // while shape still described the earlier frame. Snap to the nearer keyframe so that
        // data and shape keep describing the same thing.
        if (a.data.length !== b.data.length) {
            return (f > 0.5) ? b : a;
        }

        interpolated = new a.data.constructor(a.data.length);

        if (property === 'colors') {
            for (i = 0; i < interpolated.length; i++) {
                const r1 = (a.data[i] & 255);
                const r2 = (b.data[i] & 255);
                const g1 = ((a.data[i] >> 8) & 255);
                const g2 = ((b.data[i] >> 8) & 255);
                const b1 = ((a.data[i] >> 16) & 255);
                const b2 = ((b.data[i] >> 16) & 255);

                const rf = Math.round(r1 + f * (r2 - r1));
                const gf = Math.round(g1 + f * (g2 - g1));
                const bf = Math.round(b1 + f * (b2 - b1));

                interpolated[i] = (bf << 16) | (gf << 8) | rf;
            }
        } else if (a.data.constructor === Float16Array) {
            // the stand-in holds half-float bit patterns, which do not blend as numbers
            const { fromHalfFloat, toHalfFloat } = THREE.DataUtils;

            for (i = 0; i < interpolated.length; i++) {
                const va = fromHalfFloat(a.data[i]);

                interpolated[i] = toHalfFloat(va + f * (fromHalfFloat(b.data[i]) - va));
            }
        } else {
            for (i = 0; i < interpolated.length; i++) {
                interpolated[i] = a.data[i] + f * (b.data[i] - a.data[i]);
            }
        }

        return {
            data: interpolated,
            shape: a.shape,
        };
    }

    if (a.length !== b.length) {
        return (f > 0.5) ? b : a;
    }

    // element by element: numbers, texts, or one array per channel
    return Array.from(a, (value, index) => interpolate(value, b[index], f, property));
}

function startAutoPlay(K3D, changeParameters) {
    let lastTick = null;

    if (K3D.autoPlayed) {
        return;
    }

    K3D.autoPlayed = true;
    K3D.dispatch(K3D.events.AUTO_PLAY_CHANGE, true);

    function loop(time) {
        if (!K3D.autoPlayed) {
            return;
        }

        if (lastTick === null) {
            lastTick = time;
        }

        const { fps, timeSpeed } = K3D.parameters;

        if (Math.round((time * fps) / 1000.0) !== Math.round((lastTick * fps) / 1000.0)) {
            // on from the current time, so that a time or a speed set meanwhile is kept
            const { min, max } = getObjectsWithTimeSeriesAndMinMax(K3D);
            let newT = K3D.parameters.time + ((time - lastTick) / 1000.0) * timeSpeed;

            if (newT > max) {
                newT = max > min ? min + ((newT - min) % (max - min)) : min;
            }

            lastTick = time;
            K3D.setTime(newT);
            changeParameters('time', newT);
        }

        requestAnimationFrame(loop);
    }

    requestAnimationFrame(loop);

    if (K3D.GUI && K3D.GUI.controls) {
        K3D.GUI.controls.controllersMap.autoPlay.name('Stop loop');
    }
}

function stopAutoPlay(K3D) {
    if (!K3D.autoPlayed) {
        return;
    }

    K3D.autoPlayed = false;
    K3D.dispatch(K3D.events.AUTO_PLAY_CHANGE, false);

    if (K3D.GUI && K3D.GUI.controls) {
        K3D.GUI.controls.controllersMap.autoPlay.name('Play loop');
    }
}

module.exports = {
    refreshTimeScale(K3D, GUI) {
        const timeSeriesInfo = getObjectsWithTimeSeriesAndMinMax(K3D);

        GUI.controls.controllersMap.time.min(timeSeriesInfo.min).max(timeSeriesInfo.max)
            .step(pow10ceil(timeSeriesInfo.max - timeSeriesInfo.min) / 10000.0)
            .updateDisplay();

        if (K3D.timeSeriesAnimationGUI) {
            K3D.timeSeriesAnimationGUI.domElement.hidden = timeSeriesInfo.min === timeSeriesInfo.max;
        }
    },

    interpolateTimeSeries(json, time, interpolation = true) {
        const interpolatedJson = {};
        const changes = {};

        Object.keys(json).forEach((property) => {
            let keypoints;
            let a;
            let b;
            let i;
            let f;

            if (isTimeSeries(property, json[property])) {
                keypoints = Object.keys(json[property]).reduce((p, k) => {
                    if (!Number.isNaN(parseFloat(k))) {
                        p.push({ v: parseFloat(k), k });
                    }

                    return p;
                }, []).sort((q, w) => q.v - w.v);

                // how far from a keyframe still counts as on it
                const tolerance = keypoints.reduce(
                    (t, { v }, index) => (index > 0 ? Math.min(t, (v - keypoints[index - 1].v) * 0.01) : t),
                    0.001,
                );

                if (time <= keypoints[0].v) {
                    // clone: an object's update() writes into what it is given, and that would
                    // overwrite the stored keyframe
                    interpolatedJson[property] = clone(json[property][keypoints[0].k]);
                } else if (time >= keypoints[keypoints.length - 1].v) {
                    interpolatedJson[property] = clone(
                        json[property][keypoints[keypoints.length - 1].k],
                    );
                } else {
                    for (i = 0; i < keypoints.length; i++) {
                        if (Math.abs(keypoints[i].v - time) <= tolerance) {
                            interpolatedJson[property] = clone(json[property][keypoints[i].k]);

                            break;
                        }

                        if (keypoints[i].v > time && i > 0) {
                            if (!interpolation) {
                                interpolatedJson[property] = clone(
                                    json[property][keypoints[i - 1].k],
                                );

                                break;
                            }

                            a = keypoints[i - 1].v;
                            b = keypoints[i].v;
                            f = (time - a) / (b - a);

                            interpolatedJson[property] = interpolate(
                                json[property][keypoints[i - 1].k],
                                json[property][keypoints[i].k],
                                f,
                                property,
                            );

                            break;
                        }
                    }
                }

                changes[property] = interpolatedJson[property];
            } else {
                interpolatedJson[property] = json[property];
            }
        });

        return { json: interpolatedJson, changes };
    },

    // changes with every new series replaced by its value in `json`, already interpolated
    resolveChanges(changes, json) {
        return Object.keys(changes).reduce((resolved, key) => {
            resolved[key] = isTimeSeries(key, changes[key]) ? json[key] : changes[key];

            return resolved;
        }, {});
    },

    // the time asked for before there was a series to hold it, once `incoming` objects bring one
    adoptRequestedTime(K3D, incoming) {
        const { min, max } = getObjectsWithTimeSeriesAndMinMax(K3D, incoming);
        const requested = typeof (K3D.requestedTime) === 'number' ? K3D.requestedTime : K3D.parameters.time;

        K3D.parameters.time = Math.min(Math.max(requested, min), max);
    },

    getObjectsWithTimeSeriesAndMinMax,
    getTimeSeriesTimes,

    timeSeriesGUI(gui, K3D, changeParameters) {
        const obj = {
            togglePlay() {
                if (K3D.autoPlayed) {
                    stopAutoPlay(K3D);
                } else {
                    startAutoPlay(K3D, changeParameters);
                }
            },
        };

        gui.controllersMap = gui.controllersMap || {};

        const animationGUI = gui.addFolder('Animation').close();

        K3D.timeSeriesAnimationGUI = animationGUI;

        gui.controllersMap.time = animationGUI.add(K3D.parameters, 'time').min(0).max(1).name('time')
            .onChange((value) => {
                let time = value;

                // Snapped here rather than in setTime, which the autoplay loop drives with
                // continuous values.
                if (!K3D.parameters.timeInterpolation) {
                    const times = getTimeSeriesTimes(K3D);

                    if (times.length > 0) {
                        // setValue would fire onChange again; setTime's updateDisplay moves
                        // the slider instead.
                        time = times.reduce((closest, t) => (
                            Math.abs(t - value) < Math.abs(closest - value) ? t : closest
                        ), times[0]);
                    }
                }

                K3D.setTime(time);
                changeParameters('time', time);
            });

        gui.controllersMap.fps = animationGUI.add(K3D.parameters, 'fps').min(0).max(120).name('fps')
            .onChange((value) => {
                changeParameters('fps', value);
            });

        gui.controllersMap.timeSpeed = animationGUI.add(K3D.parameters, 'timeSpeed').min(0.1).max(5).step(0.01)
            .name(
                'timeSpeed',
            )
            .onChange((value) => {
                changeParameters('time_speed', value);
            });

        gui.controllersMap.autoPlay = animationGUI.add(obj, 'togglePlay').name('Play loop');
    },

    startAutoPlay,
    stopAutoPlay,
};
