// What the slice viewer and the volume sides share: the masks, the levels and the slice of the moment.
const { interpolateTimeSeries } = require('../../../core/lib/timeSeries');

// by the json, which every view of a widget shares: what the user set, and what a viewer put there
const masked = new WeakMap();

/**
 * The objects of slice_viewer_mask_object_ids, sectioned by the slices while a viewer shows them.
 */
function createMasks(K3D) {
    const cutHere = new Set();

    return {
        /**
         * @param {Array} planes [a, b, c, d] each
         */
        cut(planes) {
            K3D.parameters.sliceViewerMaskObjectIds.forEach((id) => {
                const json = K3D.getWorld().ObjectsListJson[id];

                if (!json) {
                    return;
                }

                const held = masked.get(json) || { original: {}, shown: {} };
                const changes = { slice_planes: planes };

                if (json.opacity === 1.0) {
                    changes.opacity = 0.95;
                }

                Object.keys(changes).forEach((key) => {
                    // set by the user since the last cut: the value to come back to
                    if (json[key] !== held.shown[key]) {
                        held.original[key] = json[key];
                    }

                    held.shown[key] = changes[key];
                    json[key] = changes[key];
                });

                masked.set(json, held);
                cutHere.add(json);

                if (json.visible) {
                    K3D.reload(json, changes, true);
                }
            });
        },

        /**
         * Gives the objects back as the user set them, but for the ids in `keep`.
         */
        release(keep = []) {
            cutHere.forEach((json) => {
                if (keep.includes(json.id)) {
                    return;
                }

                const { original, shown } = masked.get(json) || { original: {}, shown: {} };

                Object.keys(original).forEach((key) => {
                    if (json[key] === shown[key]) {
                        json[key] = original[key];
                    }
                });

                masked.delete(json);
                cutHere.delete(json);

                if (!K3D.disabling && json.visible && K3D.getWorld().ObjectsListJson[json.id] === json) {
                    K3D.reload(json, { opacity: json.opacity, slice_planes: json.slice_planes }, true)
                        .then(() => K3D.render());
                }
            });
        },
    };
}

/**
 * slice_x, slice_y and slice_z at the time shown.
 */
function currentSlices(json, K3D) {
    return interpolateTimeSeries(
        { slice_x: json.slice_x, slice_y: json.slice_y, slice_z: json.slice_z },
        K3D.parameters.time,
        K3D.parameters.timeInterpolation,
    ).json;
}

/**
 * Moves one slice by `change`, and never out of the volume; a time series moves its own.
 * @return {Boolean} whether there was a change
 */
function moveSlice(json, axis, change, count) {
    const key = `slice_${axis}`;

    if (json[key].timeSeries) {
        return false;
    }

    json[key] = Math.max(-1, Math.min(json[key] + change, count - 1));

    return change !== 0;
}

/**
 * The colour range after a drag: up and down moves it, left and right changes its width.
 * @return {Array} null when nothing changes
 */
function moveLevels(colorRange, change, speed) {
    if (colorRange.timeSeries || change.length() === 0) {
        return null;
    }

    const range = Array.from(colorRange);
    const reversed = range[0] > range[1];
    let [low, high] = reversed ? [range[1], range[0]] : range;
    const mag = (high - low) * speed;

    low += (change.y + change.x) * mag;
    high += (change.y - change.x) * mag;

    if (change.x !== 0 && low >= high) {
        low = (low + high) * 0.5 - 1;
        high = low + 2;
    }

    range.splice(0, 2, ...(reversed ? [high, low] : [low, high]));

    return range;
}

module.exports = {
    createMasks,
    currentSlices,
    moveSlice,
    moveLevels,
};
