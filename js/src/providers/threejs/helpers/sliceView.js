// What the slice viewer and the volume sides share: the masks, the levels and the slice of the moment.
const { interpolateTimeSeries } = require('../../../core/lib/timeSeries');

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

                K3D.getWorld().sections.set(json.id, planes);
                cutHere.add(json.id);

                if (json.visible) {
                    K3D.reload(json, { slice_planes: planes, opacity: json.opacity }, true);
                }
            });
        },

        /**
         * Gives the objects back as the user set them, but for the ids in `keep`.
         */
        release(keep = []) {
            cutHere.forEach((id) => {
                if (keep.includes(id)) {
                    return;
                }

                const json = K3D.getWorld().ObjectsListJson[id];

                K3D.getWorld().sections.delete(id);
                cutHere.delete(id);

                if (!K3D.disabling && json && json.visible) {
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
