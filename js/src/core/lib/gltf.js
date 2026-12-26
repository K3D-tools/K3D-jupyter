const THREE = require('three');
const FileSaver = require('file-saver');
const { GLTFExporter } = require('three/examples/jsm/exporters/GLTFExporter.js');
const timeSeries = require('./timeSeries');
const trilinearSampler = require('./helpers/trilinearSampler');

// Text is drawn as DOM over the canvas and TextureText as camera-facing sprites, so neither has
// geometry to hand over. Label is listed because it also keeps a stub line for its leader, which
// would otherwise export as a stray segment with no text on it. Text and Text2d never reach
// K3DObjects at all, so they need no entry here.
const DOM_TYPES = ['Label', 'TextureText'];

/**
 * glTF carries triangles and PBR materials, nothing else. Whatever K3D draws with a custom shader
 * has no surface to hand over - a volume is a unit cube ray-marched in the fragment stage, a
 * billboarded point is one vertex, a thick line is a ribbon the vertex stage widens - so exporting
 * their raw buffers would ship a solid that looks nothing like the render. Skipping them loses
 * those objects; exporting them would lie about them.
 * @param {THREE.Object3D} node
 * @return {boolean}
 */
function isExportable(node) {
    if (!(node.isMesh || node.isLine || node.isPoints)) {
        return false;
    }

    const material = Array.isArray(node.material) ? node.material[0] : node.material;

    // K3D's own TSL programs carry the flag the AO pass reads for the same reason
    if (!material || material.isMeshLineMaterial
        || (material.userData && material.userData.k3dCustomShader)) {
        return false;
    }

    const position = node.geometry && node.geometry.attributes.position;

    return !!position && position.count > 0;
}

// instances of a glTF mesh share its material, so points are split by colour, into at most this many
const MAX_COLOURS = 256;

function toLinear(attribute) {
    const linear = attribute.clone();
    const color = new THREE.Color();

    for (let i = 0; i < linear.count; i++) {
        color.setRGB(linear.getX(i), linear.getY(i), linear.getZ(i)).convertSRGBToLinear();
        linear.setXYZ(i, color.r, color.g, color.b);
    }

    return linear;
}

// what the shader reads off a colormap strip: only u carries the value
function withV(attribute) {
    const uv = new Float32Array(attribute.count * 2);

    for (let i = 0; i < attribute.count; i++) {
        uv[i * 2] = attribute.getX(i);
        uv[i * 2 + 1] = 0.5;
    }

    return new THREE.BufferAttribute(uv, 2);
}

// every edge of the triangles once, as pairs of vertices
function edgesOf(source) {
    const { index } = source;
    const count = index ? index.count : source.attributes.position.count;
    const at = (i) => (index ? index.getX(i) : i);
    const edges = new Map();

    for (let i = 0; i + 2 < count; i += 3) {
        for (let k = 0; k < 3; k++) {
            const a = at(i + k);
            const b = at(i + ((k + 1) % 3));

            edges.set(`${Math.min(a, b)},${Math.max(a, b)}`, [a, b]);
        }
    }

    return Array.from(edges.values()).flat();
}

// marching_cubes reads its colour out of a 3D texture: the same value, a vertex at a time
function fieldCoordinate(at, { attribute, color_range: [low, high] }) {
    const sample = trilinearSampler(attribute.data, attribute.shape);
    const u = new Float32Array(at.count);

    for (let i = 0; i < at.count; i++) {
        const t = high !== low ? (sample(at.getX(i), at.getY(i), at.getZ(i)) - low) / (high - low) : 0.5;

        // the margins of the shader
        u[i] = Math.min(Math.max(t, 0.01), 0.99);
    }

    return withV(new THREE.BufferAttribute(u, 1));
}

function exportGeometry(source, { flat, wireframe, field }) {
    const geometry = new THREE.BufferGeometry();

    if (wireframe) {
        geometry.setIndex(edgesOf(source));
    } else {
        geometry.setIndex(source.index);
        geometry.groups = source.groups;
    }
    geometry.setDrawRange(source.drawRange.start, source.drawRange.count);
    geometry.morphAttributes = source.morphAttributes;
    geometry.morphTargetsRelative = source.morphTargetsRelative;

    Object.keys(source.attributes).forEach((name) => {
        let attribute = source.attributes[name];

        // a mesh without normals is flat in glTF, and the ones a flat one carries are not drawn with
        if (attribute.isInstancedBufferAttribute || (name === 'normal' && flat)) {
            return;
        }
        if (name === 'k3dFieldCoord') {
            if (field) {
                geometry.setAttribute('uv', fieldCoordinate(attribute, field));
            }

            return;
        }
        if (name === 'color') {
            attribute = toLinear(attribute);
        }
        if (name === 'uv' && attribute.itemSize === 1) {
            attribute = withV(attribute);
        }

        geometry.setAttribute(name, attribute);
    });

    return geometry;
}

// glTF colours are linear, K3D's are displayed values
function exportMaterial(source, overrides) {
    const material = Object.create(source);

    material.uuid = THREE.MathUtils.generateUUID();
    ['color', 'emissive'].forEach((key) => {
        if (source[key]) {
            material[key] = source[key].clone().convertSRGBToLinear();
        }
    });

    return Object.assign(material, overrides);
}

// displayed RGBA of every instance: the arithmetic of the PointsMesh shader
function instanceColours(mesh) {
    const { color, attributes, opacities } = mesh.geometry.attributes;
    const { material } = mesh;
    let texels;
    let low;
    let high;

    if (attributes) {
        const canvas = material.uniforms.colormap.value.image;

        texels = canvas.getContext('2d').getImageData(0, 0, canvas.width, 1).data;
        low = material.uniforms.low.value;
        high = material.uniforms.high.value;
    }

    return Array.from({ length: mesh.count }, (unused, i) => {
        const rgba = [material.color.r, material.color.g, material.color.b, material.opacity];

        if (color) {
            [color.getX(i), color.getY(i), color.getZ(i)].forEach((c, k) => { rgba[k] *= c; });
        }
        if (texels) {
            const t = high !== low ? (attributes.getX(i) - low) / (high - low) : 0.5;
            const last = texels.length / 4 - 1;
            const texel = Math.max(0, Math.min(last, Math.floor(t * (last + 1)))) || 0;

            rgba.forEach((c, k) => { rgba[k] = c * (texels[texel * 4 + k] / 255); });
        }
        if (opacities) {
            rgba[3] *= opacities.getX(i);
        }

        return rgba;
    });
}

// one instanced mesh per colour, steps coarser than 8 bits only when there are too many of them
function exportInstances(mesh, geometry) {
    const colours = instanceColours(mesh);
    let steps = 255;
    let groups;

    do {
        groups = new Map();

        for (let i = 0; i < colours.length; i++) {
            const key = colours[i].map((c) => Math.round(Math.min(Math.max(c, 0), 1) * steps)).join();

            if (!groups.has(key)) {
                groups.set(key, []);
            }

            groups.get(key).push(i);
        }

        steps = Math.floor(steps * 0.8);
    } while (groups.size > MAX_COLOURS);

    const matrix = new THREE.Matrix4();

    return Array.from(groups.values()).map((instances) => {
        const [r, g, b, opacity] = colours[instances[0]];
        const part = new THREE.InstancedMesh(geometry, exportMaterial(mesh.material, {
            color: new THREE.Color(r, g, b).convertSRGBToLinear(),
            opacity,
            transparent: opacity < 1.0,
            vertexColors: false,
        }), instances.length);

        instances.forEach((from, to) => {
            mesh.getMatrixAt(from, matrix);
            part.setMatrixAt(to, matrix);
        });

        return part;
    });
}

/**
 * The scene as the format can hold it, beside the live one: the geometry and textures are shared,
 * what differs in glTF - colours, texture coordinates, instances - is replaced in the copy.
 * @param {THREE.Object3D} root
 * @param {Map<THREE.Object3D, String>} names what the nodes are called in the file
 * @param {Set<THREE.Object3D>} excluded nodes to leave out
 * @param {Function} jsonOf the description of the object a node belongs to
 * @return {THREE.Object3D}
 */
function exportScene(root, names, excluded, jsonOf) {
    const cached = (cache, key, make) => {
        if (!cache.has(key)) {
            cache.set(key, make());
        }

        return cache.get(key);
    };
    const geometries = new Map();
    const materials = new Map();
    const cachedMaterial = (source, overrides) => cached(materials, source, () => exportMaterial(source, overrides));

    const copy = (node) => {
        const children = node.children.filter((child) => child.visible && !excluded.has(child))
            .map(copy).filter(Boolean);
        let result = new THREE.Group();

        if (isExportable(node)) {
            const { flatShading: flat, wireframe, uniforms } = Array.isArray(node.material) ? {} : node.material;
            const field = node.geometry.attributes.k3dFieldCoord && uniforms && uniforms.colormap ? jsonOf(node) : null;
            // shared by objects drawn the same way, which only a plain one can be
            const geometry = cached(
                geometries,
                flat || wireframe || field ? node.material : node.geometry,
                () => exportGeometry(node.geometry, { flat, wireframe, field }),
            );

            if (node.isInstancedMesh) {
                const parts = exportInstances(node, geometry);

                if (parts.length === 1) {
                    [result] = parts;
                } else {
                    parts.forEach((part) => { part.name = names.get(node) || node.name; });
                    children.push(...parts);
                }
            } else {
                const material = Array.isArray(node.material)
                    ? node.material.map((m) => cachedMaterial(m)) : cachedMaterial(node.material, {
                        ...(wireframe && { wireframe: false }),
                        ...(field && { map: uniforms.colormap.value }),
                    });

                result = wireframe
                    ? new THREE.LineSegments(geometry, material) : new node.constructor(geometry, material);
            }
        } else if (children.length === 0 && node !== root) {
            return null;
        }

        result.name = names.get(node) || node.name;

        if (node.matrixAutoUpdate) {
            // the object's own, which knows of a shear
            node.updateMatrix();
        }

        result.matrix.copy(node.matrix);
        result.matrixAutoUpdate = false;

        if (children.length > 0) {
            result.add(...children);
        }

        return result;
    };

    return copy(root);
}

/**
 * Export the scene geometry as a binary glTF (.glb).
 * @memberof K3D.Core
 * @param {Object} K3D
 * @return {Promise<ArrayBuffer>}
 */
function getGLTF(K3D) {
    const world = K3D.getWorld();
    const names = new Map();
    const excluded = new Set();
    const skipped = [];

    Object.keys(world.ObjectsById).forEach((id) => {
        const object = world.ObjectsById[id];
        const json = world.ObjectsListJson[id];

        if (!object || !json) {
            return;
        }

        const label = json.name || `${json.type}_${id}`;
        let exportable = false;

        if (DOM_TYPES.indexOf(json.type) !== -1) {
            excluded.add(object);
        } else {
            object.traverse((node) => {
                exportable = exportable || isExportable(node);
            });
        }

        if (!exportable) {
            // an object the user hid still counts as exportable, so this reports only the ones
            // the format itself cannot take - otherwise an empty file has no explanation
            skipped.push(label);

            return;
        }

        // without this every node lands in the file unnamed and the importer numbers them
        names.set(object, label);
    });

    if (skipped.length > 0) {
        console.warn(
            `K3D: glTF holds no geometry for ${skipped.length} object(s), left out of the export: ${
                skipped.join(', ')}`,
        );
    }

    const scene = exportScene(world.K3DObjects, names, excluded, (node) => timeSeries.interpolateTimeSeries(
        world.ObjectsListJson[node.K3DIdentifier],
        K3D.parameters.time,
        K3D.parameters.timeInterpolation,
    ).json);

    // K3D's z up is glTF's y up: -90 degrees about x, exact
    scene.matrix.premultiply(new THREE.Matrix4().set(1, 0, 0, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 0, 0, 1));

    return new Promise((resolve, reject) => {
        new GLTFExporter().parse(
            scene,
            resolve,
            reject,
            { binary: true, onlyVisible: true },
        );
    });
}

function gltfGUI(gui, K3D) {
    const obj = {
        gltf() {
            getGLTF(K3D).then((glb) => {
                const name = K3D.parameters.name || `K3D-${Date.now()}`;

                FileSaver.saveAs(new Blob([glb], { type: 'model/gltf-binary' }), `${name}.glb`);
            }, (e) => {
                console.error('Failed to export glTF.', e);
            });
        },
    };

    gui.add(obj, 'gltf').name('Export glTF');
}

module.exports = {
    gltfGUI,
    getGLTF,
};
