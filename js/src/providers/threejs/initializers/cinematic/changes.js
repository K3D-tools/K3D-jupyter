// edits the tracer refreshes without a BVH rebuild, whatever the object is
// not opacity: it flips `transparent`, and a fast-path update measured 68 pixels off a
// fresh build on voxels (test_visual_voxels, dynamic opacity), so it rebuilds until the
// difference is understood
const MATERIAL_ONLY = ['roughness', 'metalness', 'light_scale'];
// and these on a volume only - on points and tubes the same keys are baked into vertex
// attributes, where changing one is geometry
const VOLUME_MATERIAL_ONLY = ['color_range', 'alpha_coef', 'gradient_step', 'scattering_anisotropy'];

// A headless sync addresses its diff: k3d.headless sends {id, type, ...changed}, so a
// material edit arrives carrying two keys that are bookkeeping, not content.
const BOOKKEEPING = ['id', 'type'];

// OBJECT_CHANGE names one key, OBJECT_LOADED a whole set; no payload means assume the worst
module.exports = function materialOnly(K3D, change) {
    if (!change || typeof change !== 'object') {
        return false;
    }

    const keys = change.keys || (typeof change.key === 'string' ? [change.key] : null);

    if (keys === null || keys.length === 0) {
        return false;
    }

    const json = K3D.getWorld().ObjectsListJson[change.id];
    const volume = Boolean(json) && json.type === 'Volume';

    const content = keys.filter((key) => BOOKKEEPING.indexOf(key) === -1);

    if (content.length === 0) {
        return false;
    }

    return content.every((key) => MATERIAL_ONLY.indexOf(key) !== -1
        || (volume && VOLUME_MATERIAL_ONLY.indexOf(key) !== -1));
};
