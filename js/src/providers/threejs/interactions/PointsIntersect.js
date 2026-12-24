const threeMeshBVH = require('three-mesh-bvh');
const THREE = require('three');

// How many world units one pixel covers at the object's distance. The dot shader draws a fixed
// number of pixels, so its radius is a screen length: reading it as a world size picks far too wide.
function pixelToWorld(object, raycaster, K3D) {
    const camera = raycaster.camera;
    const height = (K3D && K3D.getWorld()) ? K3D.getWorld().height : 0;

    if (!camera || !camera.isPerspectiveCamera || !height) {
        return 0.5;
    }

    const centre = new THREE.Vector3().setFromMatrixPosition(object.matrixWorld);
    const distance = camera.position.distanceTo(centre);

    return (2.0 * distance * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2.0)) / height;
}

module.exports = {
    pixelToWorld,

    prepareGeometry(geometry) {
        const bvhGeometry = geometry.clone();
        const indices = [];

        const verticesLength = bvhGeometry.attributes.position.count;
        for (let i = 0, l = verticesLength; i < l; i++) {
            indices.push(i, i, i);
        }
        bvhGeometry.setIndex(indices);

        return bvhGeometry;
    },

    Intersect(object, K3D) {
        return function (raycaster, isShown = () => true) {
            const intersects = [];

            const inverseMatrix = new THREE.Matrix4();
            inverseMatrix.copy(object.matrixWorld).invert();

            const ray = raycaster.ray.clone().applyMatrix4(inverseMatrix);
            let closestDistance = Infinity;

            // the dot shader sizes gl_PointSize in pixels, every other one in world units
            const sizeToRadius = object.userData.pointSizeInPixels
                ? pixelToWorld(object, raycaster, K3D) : 0.5;

            const { size, sizes } = object.k3dPoints;
            const largest = sizes ? sizes.reduce((max, v) => Math.max(max, v), 0) : size;
            // the spheres scale with the object, a billboard keeps its size in the world
            const isLocal = object.isInstancedMesh;
            const reach = new THREE.Vector3().setScalar(largest * 0.5);

            if (!isLocal) {
                const e = inverseMatrix.elements;

                reach.set(
                    Math.hypot(e[0], e[4], e[8]),
                    Math.hypot(e[1], e[5], e[9]),
                    Math.hypot(e[2], e[6], e[10]),
                ).multiplyScalar(largest * sizeToRadius);
            }

            let ret = null;

            // the BVH sorted the index buffer it was built on, so the slot it reports is not
            // the point number; the index it kept still says which point each slot holds
            const bvhIndex = object.geometry.boundsTree.geometry.index;

            object.geometry.boundsTree.shapecast({
                boundsTraverseOrder(box) {
                    return box.distanceToPoint(ray.origin);
                },
                intersectsBounds(box, isLeaf, score) {
                    if (score > closestDistance) {
                        return threeMeshBVH.NOT_INTERSECTED;
                    }

                    box.expandByVector(reach);
                    return ray.intersectsBox(box) ? threeMeshBVH.INTERSECTED : threeMeshBVH.NOT_INTERSECTED;
                },
                intersectsTriangle(triangle, triangleIndex) {
                    const point = bvhIndex.getX(triangleIndex * 3);
                    const radius = (sizes ? sizes[point] : size) * sizeToRadius;
                    const worldPoint = triangle.a.clone().applyMatrix4(object.matrixWorld);
                    const distanceSq = isLocal ? ray.distanceSqToPoint(triangle.a)
                        : raycaster.ray.distanceSqToPoint(worldPoint);

                    if (distanceSq < radius * radius) {
                        const distanceToPoint = ray.origin.distanceTo(triangle.a);

                        if (distanceToPoint < closestDistance && isShown(worldPoint)) {
                            closestDistance = distanceToPoint;

                            ret = {
                                object,
                                point: worldPoint,
                                distance: raycaster.ray.origin.distanceTo(worldPoint),
                                index: point,
                            };
                        }
                    }
                },
            });

            if (closestDistance !== Infinity) {
                intersects.push(ret);
            }

            return intersects;
        };
    },
};
