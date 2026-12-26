const THREE = require('three');
const { interpolateTimeSeries } = require('../../../core/lib/timeSeries');
const { pixelToWorld } = require('./PointsIntersect');

// how far from the drawn line, in pixels, still counts as pointing at it
const TOLERANCE = 4;

// Where the planes cut the triangles - what the vertex shader of the section outline draws.
function cutTriangles(geometry, planes) {
    const { position, next1 } = geometry.attributes;
    const corners = [new THREE.Vector3(), new THREE.Vector3(), new THREE.Vector3()];
    const segments = [];

    for (let face = 0; face < position.count / 2; face++) {
        corners[0].fromBufferAttribute(position, face * 2);
        corners[1].fromBufferAttribute(position, face * 2 + 1);
        corners[2].fromBufferAttribute(next1, face * 2);

        for (let i = 0; i < planes.length; i++) {
            const distances = corners.map((corner) => planes[i].dot(corner) + planes[i].w);
            const ends = [];

            for (let a = 0; a < 3; a++) {
                const b = (a + 1) % 3;

                if ((distances[a] < 0) !== (distances[b] < 0)) {
                    ends.push(corners[a].clone().lerp(corners[b], distances[a] / (distances[a] - distances[b])));
                }
            }

            // the shader stops at the first plane that cuts the triangle
            if (ends.length === 2) {
                segments.push({ face, ends });
                break;
            }
        }
    }

    return segments;
}

/**
 * Picking for the section outline of a mesh with slice_planes. The geometry holds the triangles
 * and the shader moves their edges onto the plane, so a ray against the geometry hits nothing drawn.
 */
module.exports = function (object, K3D) {
    let segments = [];
    let cutBy = null;

    return function (raycaster, isShown = () => true) {
        const { slicePlanes, slicePlanesCount } = object.material.uniforms;
        const planes = slicePlanes.value.slice(0, slicePlanesCount.value)
            .map((p) => Object.assign(new THREE.Vector3(p.x, p.y, p.z), { w: p.w }));
        const key = JSON.stringify([planes, object.geometry.attributes.position.version]);

        if (key !== cutBy) {
            segments = cutTriangles(object.geometry, planes);
            cutBy = key;
        }

        const start = new THREE.Vector3();
        const end = new THREE.Vector3();
        const onRay = new THREE.Vector3();
        const onSegment = new THREE.Vector3();
        let hit = null;

        segments.forEach(({ face, ends }) => {
            start.copy(ends[0]).applyMatrix4(object.matrixWorld);
            end.copy(ends[1]).applyMatrix4(object.matrixWorld);

            const gapSq = raycaster.ray.distanceSqToSegment(start, end, onRay, onSegment);
            const distance = raycaster.ray.origin.distanceTo(onRay);
            const reach = pixelToWorld(onSegment, raycaster, K3D) * TOLERANCE;

            if (gapSq <= reach * reach && (hit === null || distance < hit.distance) && isShown(onSegment)) {
                hit = { face, distance, point: onSegment.clone() };
            }
        });

        if (hit === null) {
            return [];
        }

        const { position, next1 } = object.geometry.attributes;
        const triangle = new THREE.Triangle(
            new THREE.Vector3().fromBufferAttribute(position, hit.face * 2),
            new THREE.Vector3().fromBufferAttribute(position, hit.face * 2 + 1),
            new THREE.Vector3().fromBufferAttribute(next1, hit.face * 2),
        );
        const { indices } = interpolateTimeSeries(
            { indices: K3D.getWorld().ObjectsListJson[object.K3DIdentifier].indices },
            K3D.parameters.time,
            K3D.parameters.timeInterpolation,
        ).json;
        const [a, b, c] = indices.data.slice(hit.face * 3, hit.face * 3 + 3);

        return [{
            object,
            point: hit.point,
            distance: hit.distance,
            faceIndex: hit.face,
            face: {
                a, b, c, normal: triangle.getNormal(new THREE.Vector3()),
            },
        }];
    };
};
