// The three ways to draw a line, each shared by Line (a strip) and Lines (edges).
// `what` names the object in warnings, `edgesOf` gives its edges or null for a strip.
const THREE = require('three');
const colorMapHelper = require('../../../core/lib/helpers/colorMap');
const MeshLine = require('./THREE.MeshLine')(THREE);
const Fn = require('./Fn');
const {
    COLORING_KEYS, lineBuffers, changedLineBuffers, tubeGeometry,
} = require('./LineData');

const { areAllChangesResolve, commonUpdate, computeFiniteBounds } = Fn;

function remember(object, config, edges, buffers) {
    // not in userData, which a glTF export writes out
    object.k3dLine = {
        edges,
        verticesLength: config.vertices.data.length,
        colorMapped: Boolean(buffers.uvs),
    };
}

// the colormap is a texture and hides the colours: their change leaves the geometry as it is
function keepsGeometry(buffers, keys) {
    return Boolean(buffers.uvs) && keys.every((key) => ['color_map', 'color', 'colors'].includes(key));
}

function strategy(create, applyBuffers, what) {
    return {
        create,

        update(config, changes, obj, K3D) {
            const resolvedChanges = {};
            const keys = ['vertices', ...COLORING_KEYS].filter((key) => Fn.hasChanged(changes, key));

            if (keys.length > 0) {
                const buffers = changedLineBuffers(config, changes, obj, what);

                if (buffers === null) {
                    return false;
                }

                applyBuffers(obj, buffers, keys);

                keys.forEach((key) => {
                    resolvedChanges[key] = null;
                });
            }

            commonUpdate(config, changes, resolvedChanges, obj, K3D);

            if (areAllChangesResolve(changes, resolvedChanges)) {
                return Promise.resolve({ json: config, obj });
            }

            return false;
        },
    };
}

function simple(what, LineClass, edgesOf) {
    function create(config) {
        const geometry = new THREE.BufferGeometry();
        const material = new THREE.MeshBasicMaterial({
            opacity: config.opacity,
            depthWrite: config.opacity === 1.0,
            transparent: config.opacity !== 1.0,
        });
        const object = new LineClass(geometry, material);
        const edges = edgesOf(config);
        const buffers = lineBuffers(config, edges, what);

        geometry.setAttribute('position', new THREE.BufferAttribute(buffers.positions, 3));

        if (buffers.uvs) {
            Fn.handleColorMap(geometry, buffers.colorMap, null, null, material);
            geometry.setAttribute('uv', new THREE.BufferAttribute(buffers.uvs, 1));
        } else {
            material.setValues({ vertexColors: true });
            geometry.setAttribute('color', new THREE.BufferAttribute(buffers.colors, 3));
        }

        computeFiniteBounds(geometry);
        remember(object, config, edges, buffers);
        Fn.skipWhenEmpty(object);
        Fn.applyModelMatrix(object, config.model_matrix);

        return Promise.resolve(object);
    }

    function applyBuffers(obj, buffers, keys) {
        const { position, uv, color } = obj.geometry.attributes;

        if (keys.includes('vertices')) {
            position.copyArray(buffers.positions).needsUpdate = true;
            computeFiniteBounds(obj.geometry);
        }

        if (buffers.uvs) {
            if (!keepsGeometry(buffers, keys)) {
                uv.copyArray(buffers.uvs).needsUpdate = true;
            }
        } else {
            color.copyArray(buffers.colors).needsUpdate = true;
        }

        if (buffers.uvs && keys.includes('color_map')) {
            obj.material.map.image = colorMapHelper.createCanvasGradient(buffers.colorMap, 1024, 1);
            obj.material.map.needsUpdate = true;
        }
    }

    return strategy(create, applyBuffers, what);
}

function thick(what, edgesOf) {
    const setGeometry = (line, buffers, edges) => {
        line.setGeometry(buffers.positions, edges !== null, null, buffers.colors, buffers.uvs);
        computeFiniteBounds(line.geometry);
    };

    function create(config, K3D) {
        config.width = typeof (config.width) !== 'undefined' ? config.width : 0.1;

        const material = new MeshLine.MeshLineMaterial({
            color: new THREE.Color(1, 1, 1),
            opacity: config.opacity,
            sizeAttenuation: true,
            lineWidth: config.width,
            resolution: new THREE.Vector2(K3D.getWorld().width, K3D.getWorld().height),
            side: THREE.DoubleSide,
        }, K3D);
        const edges = edgesOf(config);
        const buffers = lineBuffers(config, edges, what);
        const line = new MeshLine.MeshLine();

        if (buffers.uvs) {
            const texture = new THREE.CanvasTexture(
                colorMapHelper.createCanvasGradient(buffers.colorMap, 1024, 1),
                THREE.UVMapping,
                THREE.ClampToEdgeWrapping,
                THREE.ClampToEdgeWrapping,
                THREE.NearestFilter,
                THREE.NearestFilter,
            );
            texture.needsUpdate = true;

            material.uniforms.useMap.value = 1.0;
            material.uniforms.map.value = texture;
        }

        setGeometry(line, buffers, edges);

        const object = new THREE.Mesh(line.geometry, material);

        object.userData.meshLine = line;
        remember(object, config, edges, buffers);
        Fn.skipWhenEmpty(object);
        Fn.applyModelMatrix(object, config.model_matrix);

        const resizelistenerId = K3D.on(K3D.events.RESIZED, () => {
            // update outlines
            object.material.uniforms.resolution.value.x = K3D.getWorld().width;
            object.material.uniforms.resolution.value.y = K3D.getWorld().height;
        });

        object.onRemove = function () {
            K3D.off(K3D.events.RESIZED, resizelistenerId);
            if (object.material.uniforms.map.value) {
                object.material.uniforms.map.value.dispose();
                object.material.uniforms.map.value = undefined;
            }
        };

        return Promise.resolve(object);
    }

    function applyBuffers(obj, buffers, keys) {
        if (!keepsGeometry(buffers, keys)) {
            setGeometry(obj.userData.meshLine, buffers, obj.k3dLine.edges);
        }

        if (buffers.uvs && keys.includes('color_map')) {
            const texture = obj.material.uniforms.map.value;

            texture.image = colorMapHelper.createCanvasGradient(buffers.colorMap, 1024, 1);
            texture.needsUpdate = true;
        }
    }

    return strategy(create, applyBuffers, what);
}

function mesh(what, edgesOf) {
    return {
        create(config, K3D) {
            config.radial_segments = typeof (config.radial_segments) !== 'undefined' ? config.radial_segments : 8;
            config.width = typeof (config.width) !== 'undefined' ? config.width : 0.1;
            config.roughness = typeof (config.roughness) !== 'undefined' ? config.roughness : 0.4;
            config.metalness = typeof (config.metalness) !== 'undefined' ? config.metalness : 0.0;

            const material = new THREE.MeshStandardMaterial({
                emissive: 0,
                roughness: config.roughness,
                metalness: config.metalness,
                side: THREE.DoubleSide,
                wireframe: false,
                opacity: config.opacity,
                transparent: config.opacity !== 1.0,
            });

            if (K3D.parameters.depthPeels === 0) {
                material.depthWrite = config.opacity === 1.0;
            } else {
                material.transparent = false;
                material.blending = THREE.NoBlending;
                K3D.peelMaterial(material);
                material.userData.k3dPeelDepthOut = true;
            }

            const geometry = tubeGeometry(config, edgesOf(config), config.width, config.radial_segments, what);

            if (geometry.attributes.uv) {
                Fn.handleColorMap(geometry, config.color_map.data, config.color_range, null, material);
            } else {
                material.setValues({ vertexColors: true });
            }

            computeFiniteBounds(geometry);

            const object = new THREE.Mesh(geometry, material);

            Fn.skipWhenEmpty(object);
            Fn.applyModelMatrix(object, config.model_matrix);

            return Promise.resolve(object);
        },

        // the tube is built around the data: everything but the shared traits rebuilds it
        update(config, changes, obj, K3D) {
            const resolvedChanges = {};

            commonUpdate(config, changes, resolvedChanges, obj, K3D);

            if (areAllChangesResolve(changes, resolvedChanges)) {
                return Promise.resolve({ json: config, obj });
            }

            return false;
        },
    };
}

function normalizeLine(config) {
    config.visible = typeof (config.visible) !== 'undefined' ? config.visible : true;
    config.color = typeof (config.color) !== 'undefined' ? config.color : 0xff00;
    config.opacity = typeof (config.opacity) !== 'undefined' ? config.opacity : 1.0;
    config.shader = typeof (config.shader) !== 'undefined' ? config.shader : 'simple';
}

/**
 * Loader strategy of a line object, in the shader its json asks for.
 * @param {String} what
 * @param {Function} LineClass THREE's class for the one pixel wide shader
 * @param {Function} edgesOf
 */
function lineStrategy(what, LineClass, edgesOf) {
    return Fn.byShader({
        simple: simple(what, LineClass, edgesOf),
        thick: thick(what, edgesOf),
        mesh: mesh(what, edgesOf),
    }, (shader) => (['simple', 'mesh'].includes(shader) ? shader : 'thick'), normalizeLine);
}

module.exports = { lineStrategy };
