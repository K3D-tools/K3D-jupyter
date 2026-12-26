const THREE = require('three');

// what a zero scale becomes, against the largest axis: too small to see, still invertible
const COLLAPSED_AXIS = 1e-6;

/**
 * Matrix4 of a row-major model_matrix; nothing given is the identity. A zero scale stays
 * invertible, because three reads a singular matrix back as "no scale at all".
 */
function modelMatrix(field) {
    const matrix = new THREE.Matrix4();
    const data = field && (field.data || field);

    if (!data || data.length !== 16) {
        return matrix;
    }

    matrix.set(...data);

    // not extractBasis: it answers a singular matrix with the identity's axes
    const axes = [0, 1, 2].map((i) => new THREE.Vector3().setFromMatrixColumn(matrix, i));
    const lengths = axes.map((axis) => axis.length());
    const kept = [0, 1, 2].filter((i) => lengths[i] !== 0);

    if (kept.length === 3) {
        return matrix;
    }

    const size = COLLAPSED_AXIS * (Math.max(...lengths) || 1.0);

    // the unturned axes, or the least turned ones around the axis that is left
    if (kept.length < 2) {
        const turn = new THREE.Quaternion();

        if (kept.length === 1) {
            const unit = new THREE.Vector3().setComponent(kept[0], 1);

            turn.setFromUnitVectors(unit, axes[kept[0]].clone().normalize());
        }

        axes.forEach((axis, i) => {
            if (lengths[i] === 0) {
                axis.set(0, 0, 0).setComponent(i, 1).applyQuaternion(turn);
            }
        });
    }

    [0, 1, 2].forEach((i) => {
        if (axes[i].lengthSq() === 0) {
            axes[i].crossVectors(axes[(i + 1) % 3], axes[(i + 2) % 3]);
        }

        if (lengths[i] === 0) {
            axes[i].normalize().multiplyScalar(size);
        }
    });

    const translation = new THREE.Vector3().setFromMatrixPosition(matrix);

    return matrix.makeBasis(axes[0], axes[1], axes[2]).setPosition(translation);
}

/** The matrix as a row-major trait value. */
function toTrait(matrix) {
    return { data: new Float32Array(matrix.clone().transpose().elements), shape: [4, 4] };
}

/**
 * Between two model matrices: position, rotation and scale each on their own, and what they
 * cannot hold - a shear - blended on top.
 */
function interpolateModelMatrix(a, b, f) {
    const [from, to] = [a, b].map((field) => {
        const matrix = modelMatrix(field);
        const part = {
            translation: new THREE.Vector3(), rotation: new THREE.Quaternion(), scale: new THREE.Vector3(),
        };

        matrix.decompose(part.translation, part.rotation, part.scale);
        // of a sheared matrix it does not come out a unit one
        part.rotation.normalize();
        part.rest = new THREE.Matrix4().compose(part.translation, part.rotation, part.scale).invert().multiply(matrix);

        return part;
    });

    // out of nothing, or into it: there is no turn of its own to start from
    [[a, from, to], [b, to, from]].forEach(([field, part, other]) => {
        const data = field && (field.data || field);

        if (data && data.length === 16 && [0, 1, 2, 4, 5, 6, 8, 9, 10].every((i) => data[i] === 0)) {
            part.rotation.copy(other.rotation);
            part.rest.copy(other.rest);
        }
    });

    const matrix = new THREE.Matrix4().compose(
        from.translation.lerp(to.translation, f),
        from.rotation.slerp(to.rotation, f),
        from.scale.lerp(to.scale, f),
    );

    if ([from, to].some(({ rest }) => rest.elements.some((v, i) => Math.abs(v - (i % 5 === 0 ? 1 : 0)) > 1e-5))) {
        const { elements } = from.rest;

        to.rest.elements.forEach((v, i) => {
            elements[i] += f * (v - elements[i]);
        });
        matrix.multiply(from.rest);
    }

    return toTrait(matrix);
}

module.exports = { modelMatrix, interpolateModelMatrix };
