const THREE = require('three');
const { MeshBVH } = require('three-mesh-bvh');
const { viewModes } = require('../../../core/lib/viewMode');

function updateObject(object, chunk) {
    const newMesh = chunk.voxel.getVoxelChunkObject(chunk.voxel.generate());
    let i;

    for (i = 0; i < chunk.children.length; i++) {
        const previous = chunk.children[i].geometry;

        chunk.children[i].geometry = newMesh.children[i].geometry;

        // the old buffers stay on the GPU otherwise, and the tree describes them
        if (previous && previous !== chunk.children[i].geometry) {
            previous.boundsTree = null;
            previous.dispose();
        }
    }

    const { geometry } = chunk.children[0];

    // every pointer move casts a ray at it, and the tree sorts the faces as it does on creation
    if (geometry.attributes.position.count > 0) {
        geometry.boundsTree = new MeshBVH(geometry);
    }

    if (object.outlineBatches) {
        object.outlineBatches.set(chunk, newMesh.outlines);
    }
}

function findChunk(object, { x, y, z }) {
    return object.children.find(({ voxel }) => voxel
        && [x, y, z].every((v, i) => v >= voxel.chunk.offset[i] && v < voxel.chunk.offset[i] + voxel.chunk.size[i]));
}

/**
 * Writes one voxel and remeshes what shows it. Safe to repeat on data another view has edited already.
 */
function paint(object, coordinate, value) {
    const { x, y, z } = coordinate;
    const chunk = findChunk(object, coordinate);

    if (!chunk) {
        return;
    }

    const { voxels, offset, size } = chunk.voxel.chunk;

    if (voxels instanceof Uint8Array) {
        voxels[x + (y + z * object.voxelSize.height) * object.voxelSize.width] = value;
    } else {
        // setEdited, not set(..., true): the fifth argument means "skip the neighbouring
        // chunks" in a voxel group and "also update the sparse array" in sparse voxels, so
        // one flag could not be right for both and a voxel on a chunk border was dropped
        voxels.setEdited(x, y, z, value);
    }

    updateObject(object, chunk);

    // a voxel on a chunk face changes what the neighbour's mesher sees across it
    ['x', 'y', 'z'].forEach((axis, i) => {
        [[offset[i], -1], [offset[i] + size[i] - 1, 1]].forEach(([face, step]) => {
            if (coordinate[axis] === face) {
                const neighbour = findChunk(object, { ...coordinate, [axis]: face + step });

                if (neighbour) {
                    updateObject(object, neighbour);
                }
            }
        });
    });
}

/**
 * Interactions handlers for Voxels object
 * @memberof K3D.Providers.ThreeJS.Interactions
 */
module.exports = function (object, mesh, rollOverMesh, K3D) {
    function getVoxelCoordinate(intersect, outside) {
        const matrix = (new THREE.Matrix4()).copy(mesh.matrixWorld).invert();
        const point = intersect.point.clone().applyMatrix4(matrix);
        // of the geometry, as the point is now
        const normal = intersect.face.normal.clone();
        const dir = outside ? 0.5 : -0.5;

        point.add(
            normal.multiplyScalar(
                dir / Math.max(object.voxelSize.width, object.voxelSize.height, object.voxelSize.length),
            ),
        );

        const x = Math.floor(point.x * object.voxelSize.width) + mesh.voxel.chunk.offset[0];
        const y = Math.floor(point.y * object.voxelSize.height) + mesh.voxel.chunk.offset[1];
        const z = Math.floor(point.z * object.voxelSize.length) + mesh.voxel.chunk.offset[2];

        if (x < 0 || y < 0 || z < 0
            || x >= object.voxelSize.width || y >= object.voxelSize.height || z >= object.voxelSize.length) {
            return false;
        }

        return {
            x,
            y,
            z,
        };
    }

    // true only when the marker moved: every frame hovers again, and would ask for the next one
    function onHover(intersect, outside) {
        const voxelCoordinate = getVoxelCoordinate(intersect, outside);

        if (!voxelCoordinate) {
            return false;
        }

        const position = new THREE.Vector3(
            voxelCoordinate.x / object.voxelSize.width,
            voxelCoordinate.y / object.voxelSize.height,
            voxelCoordinate.z / object.voxelSize.length,
        );

        if (rollOverMesh.visible && rollOverMesh.position.equals(position)) {
            return false;
        }

        rollOverMesh.visible = true;
        rollOverMesh.position.copy(position);

        return true;
    }

    function onHoverCallback(intersect) {
        const moved = onHover(intersect, false);

        if (moved) {
            K3D.dispatch(K3D.events.OBJECT_HOVERED, {
                coord: getVoxelCoordinate(intersect, false),
                K3DIdentifier: object.K3DIdentifier,
            });
        }

        return moved;
    }

    function onClickPaint(intersect, outside) {
        const coord = getVoxelCoordinate(intersect, outside);

        if (!coord) {
            return false;
        }

        const value = K3D.parameters.voxelPaintColor;

        paint(object, coord, value);
        K3D.dispatch(K3D.events.VOXELS_PAINTED, { id: object.K3DIdentifier, coord, value });

        rollOverMesh.visible = false;

        return true;
    }

    function onClickCallback(intersect) {
        const voxelCoordinate = getVoxelCoordinate(intersect, false);

        if (voxelCoordinate) {
            K3D.dispatch(K3D.events.VOXELS_CALLBACK, { coord: voxelCoordinate, object });
        }

        return false;
    }

    return {
        onHover(intersect, viewMode) {
            switch (viewMode) {
                case viewModes.add:
                    return onHover(intersect, true);
                case viewModes.change:
                    return onHover(intersect, false);
                case viewModes.callback:
                    return onHoverCallback(intersect);
                default:
                    return false;
            }
        },
        onLeave() {
            const { visible } = rollOverMesh;

            rollOverMesh.visible = false;

            return visible;
        },
        onClick(intersect, viewMode) {
            switch (viewMode) {
                case viewModes.add:
                    return onClickPaint(intersect, true);
                case viewModes.change:
                    return onClickPaint(intersect, false);
                case viewModes.callback:
                    return onClickCallback(intersect);
                default:
                    return false;
            }
        },
    };
};

module.exports.paint = paint;
