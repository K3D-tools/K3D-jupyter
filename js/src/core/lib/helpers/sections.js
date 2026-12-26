// The planes a slice viewer cuts its masks with, by object id, in the world of the plot that shows
// it: the json is shared by the views of a widget and goes to a snapshot, so it stays the user's.

/**
 * The opacity a mask is drawn with: slightly transparent when it would be opaque
 * @param {Number} opacity
 */
function sectionOpacity(opacity) {
    return opacity === 1.0 ? 0.95 : opacity;
}

/**
 * The description an object is drawn from: its json, or a copy with the cut of the viewer
 * @param {Object} K3D
 * @param {Object} json
 */
function sectioned(K3D, json) {
    const planes = K3D.getWorld().sections.get(json.id);

    return planes ? { ...json, slice_planes: planes, opacity: sectionOpacity(json.opacity) } : json;
}

/**
 * The same for the changes of an edit, which are not to undo the cut
 */
function sectionedChanges(K3D, json, changes) {
    const planes = K3D.getWorld().sections.get(json.id);

    if (!planes || !changes) {
        return changes;
    }

    const result = { ...changes };

    if ('slice_planes' in result) {
        result.slice_planes = planes;
    }

    if ('opacity' in result) {
        result.opacity = sectionOpacity(result.opacity);
    }

    return result;
}

module.exports = { sectioned, sectionedChanges };
