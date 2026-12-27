// The arrows of Vectors and VectorField: shafts as one ribbon geometry, heads as merged cones.
const THREE = require('three');
const BufferGeometryUtils = require('three/examples/jsm/utils/BufferGeometryUtils');
const MeshLine = require('./THREE.MeshLine')(THREE);
const Fn = require('./Fn');

/**
 * Adds the arrows to `object` and keeps their line width right when the plot is resized.
 * @param {THREE.Group} object
 * @param {Object} K3D
 * @param {Object} arrows
 * @param {Array} arrows.origins xyz per arrow
 * @param {Array} arrows.vectors xyz per arrow, from its origin
 * @param {Float32Array} arrows.colors rgb of the origin and rgb of the head per arrow
 * @param {Boolean} arrows.useHead
 * @param {Number} arrows.headSize
 * @param {Number} arrows.lineWidth
 * @return {Function} to call when the object is removed; takes the arrows' GPU resources with it
 */
module.exports = function addArrows(object, K3D, {
    origins, vectors, colors, useHead, headSize, lineWidth,
}) {
    const headHeight = 0.2 * headSize;
    const cone = useHead ? new THREE.CylinderGeometry(0, 0.025 * headSize, headHeight, 5, 1)
        .translate(0, -0.1 * headSize, 0) : null;
    const lineVertices = [];
    const lineColors = [];
    const meshes = [];
    let heads = null;

    for (let i = 0; i < vectors.length; i += 3) {
        const origin = new THREE.Vector3().fromArray(origins, i);
        const destination = new THREE.Vector3().fromArray(vectors, i).add(origin);

        // one arrow without a position would take the bounds of all the others with it, and one
        // without a length has no direction to show
        if (Number.isFinite(destination.x + destination.y + destination.z)
            && (vectors[i] !== 0 || vectors[i + 1] !== 0 || vectors[i + 2] !== 0)) {
            const color = colors.subarray(i * 2, i * 2 + 6);

            heads = Fn.generateArrow(
                cone,
                lineVertices,
                heads,
                origin,
                destination,
                new THREE.Color(color[3], color[4], color[5]),
                headHeight,
            );
            lineColors.push(...color);
        }
    }

    if (lineVertices.length === 0) {
        return () => {};
    }

    if (heads) {
        const geometry = BufferGeometryUtils.mergeGeometries(heads);

        Fn.computeFiniteBounds(geometry);
        meshes.push(new THREE.Mesh(geometry, new THREE.MeshBasicMaterial({ vertexColors: true })));
    }

    const line = new MeshLine.MeshLine();
    const material = new MeshLine.MeshLineMaterial({
        color: new THREE.Color(1, 1, 1),
        opacity: 1.0,
        sizeAttenuation: true,
        transparent: true,
        lineWidth,
        resolution: new THREE.Vector2(K3D.getWorld().width, K3D.getWorld().height),
        side: THREE.DoubleSide,
    }, K3D);

    line.setGeometry(new Float32Array(lineVertices), true, null, lineColors);
    Fn.computeFiniteBounds(line.geometry);
    meshes.push(new THREE.Mesh(line.geometry, material));
    object.add(...meshes);

    const resizelistenerId = K3D.on(K3D.events.RESIZED, () => {
        material.uniforms.resolution.value.x = K3D.getWorld().width;
        material.uniforms.resolution.value.y = K3D.getWorld().height;
    });

    return () => {
        K3D.off(K3D.events.RESIZED, resizelistenerId);

        meshes.forEach((mesh) => {
            mesh.geometry.dispose();
            mesh.material.dispose();
        });
    };
};
