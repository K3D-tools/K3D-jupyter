const THREE = require('three');
const { decodeFloat16 } = require('../../../core/lib/helpers/math');
const { volumeChannels } = require('../helpers/Fn');
const { textureData } = require('../helpers/gpu');

/**
 * Interactions handlers for VolumeSlice object
 * @memberof K3D.Providers.ThreeJS.Interactions
 */

function prepareParam(param) {
    const field = param.object.material.uniforms.fields[0];
    const data = textureData(field.texture);
    const isFloat16 = data instanceof Uint16Array;
    // a chunked volume has no texture of the whole space: its size is the field's
    const volumeData = field.sparse
        ? { width: field.size.x, height: field.size.y, depth: field.size.z }
        : field.texture.source.data;

    // voxel i fills i/N to (i + 1)/N of the box
    const local = param.object.worldToLocal(param.point.clone()).addScalar(0.5);
    const coord = local.multiply(
        new THREE.Vector3(volumeData.width, volumeData.height, volumeData.depth),
    ).floor();

    coord.x = Math.min(Math.max(coord.x, 0), volumeData.width - 1);
    coord.y = Math.min(Math.max(coord.y, 0), volumeData.height - 1);
    coord.z = Math.min(Math.max(coord.z, 0), volumeData.depth - 1);

    const index = (coord.z * volumeData.height + coord.y) * volumeData.width + coord.x;
    const channels = volumeChannels(field.shape);
    let value = field.sparse ? field.field.at(coord.x, coord.y, coord.z) : data[index];

    if (field.sparse && typeof (value) === 'undefined') {
        // no chunk here
        value = field.field.fill;
    } else if (channels > 1) {
        // the texture is RGBA whatever the volume came as
        value = Array.from(data.subarray(index * 4, index * 4 + channels));
    } else if (isFloat16) {
        value = decodeFloat16(value);
    }

    return {
        position: param.point.toArray(),
        normal: param.face.normal.toArray(),
        distance: param.distance,
        face_index: param.faceIndex,
        face: [param.face.a, param.face.b, param.face.c],
        uv: param.uv,
        coord: [coord.x, coord.y, coord.z],
        K3DIdentifier: param.object.K3DIdentifier,
        value,
    };
}

module.exports = function (object, K3D) {
    return {
        onHover(intersect) {
            K3D.dispatch(K3D.events.OBJECT_HOVERED, prepareParam(intersect));
            return false;
        },
        onClick(intersect) {
            K3D.dispatch(K3D.events.OBJECT_CLICKED, prepareParam(intersect));
            return false;
        },
    };
};
