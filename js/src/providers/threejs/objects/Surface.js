const THREE = require('three');
const colorMapHelper = require('../../../core/lib/helpers/colorMap');
const interactionsHelper = require('../helpers/Interactions');
const { handleColorMap } = require('../helpers/Fn');
const { areAllChangesResolve } = require('../helpers/Fn');
const { currentValue } = require('../helpers/Fn');
const { commonUpdate } = require('../helpers/Fn');
const { scaleToColorRange } = require('../helpers/Fn');

/**
 * Loader strategy to handle Surface object
 * @method MarchingCubes
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @return {Object} 3D object ready to render
 */
module.exports = {
    create(config, K3D) {
        config.visible = typeof (config.visible) !== 'undefined' ? config.visible : true;
        config.color = typeof (config.color) !== 'undefined' ? config.color : 255;
        config.wireframe = typeof (config.wireframe) !== 'undefined' ? config.wireframe : false;
        config.flat_shading = typeof (config.flat_shading) !== 'undefined' ? config.flat_shading : true;
        config.opacity = typeof (config.opacity) !== 'undefined' ? config.opacity : 1.0;
        config.roughness = typeof (config.roughness) !== 'undefined' ? config.roughness : 0.4;
        config.metalness = typeof (config.metalness) !== 'undefined' ? config.metalness : 0.0;

        const heights = config.heights.data;
        const width = config.heights.shape[1];
        const height = config.heights.shape[0];
        const modelMatrix = new THREE.Matrix4();
        const MaterialConstructor = config.wireframe ? THREE.MeshBasicMaterial : THREE.MeshStandardMaterial;
        const colorRange = config.color_range;
        const colorMap = (config.color_map && config.color_map.data) || null;
        const attribute = (config.attribute && config.attribute.data) || null;
        const materialParams = {
            color: config.color,
            opacity: config.opacity,
            depthWrite: config.opacity === 1.0,
            transparent: config.opacity !== 1.0,
            side: THREE.DoubleSide,
            wireframe: config.wireframe,
        };

        if (!config.wireframe) {
            materialParams.emissive = 0;
            materialParams.roughness = config.roughness;
            materialParams.metalness = config.metalness;
            materialParams.flatShading = config.flat_shading;
        }

        const material = new MaterialConstructor(materialParams);

        // without this the whole frame falls back to the slow peeling path (scenePeelsWithMrt
        // refuses a scene with one unprepared material) and a translucent surface is blended
        // into the peel layers instead of being peeled
        if (K3D.parameters.depthPeels !== 0) {
            material.blending = THREE.NoBlending;
            K3D.peelMaterial(material);
            material.userData.k3dPeelDepthOut = true;
        }

        const geometry = new THREE.BufferGeometry();
        const vertices = new Float32Array(width * height * 3);
        const indices = [];
        let x;
        let y;
        let i;
        let p;

        for (y = 0, i = 0, p = 0; y < height; y++) {
            for (x = 0; x < width; x++, p++, i += 3) {
                vertices[i] = x / (width - 1);
                vertices[i + 1] = y / (height - 1);
                vertices[i + 2] = heights[p];
            }
        }

        for (y = 0, i = 0; y < height - 1; y++) {
            for (x = 0; x < width - 1; x++, i += 6) {
                indices[i] = x + y * width;
                indices[i + 1] = x + 1 + y * width;
                indices[i + 3] = indices[i + 1];
                indices[i + 2] = x + (y + 1) * width;
                indices[i + 5] = indices[i + 2];
                indices[i + 4] = x + 1 + (y + 1) * width;
            }
        }

        geometry.setAttribute('position', new THREE.BufferAttribute(vertices, 3));
        geometry.setIndex(indices);

        if (config.flat_shading === false) {
            geometry.computeVertexNormals();
        }

        if (attribute && colorRange && colorMap && attribute.length > 0
            && colorRange.length > 0 && colorMap.length > 0) {
            handleColorMap(geometry, colorMap, colorRange, attribute, material);
        }

        geometry.computeBoundingSphere();
        geometry.computeBoundingBox();

        const object = new THREE.Mesh(geometry, material);

        // the x/y lattice is derived from the shape - a same-shape heights update
        // only rewrites the z components
        object.userData.heightsShape = [config.heights.shape[0], config.heights.shape[1]];

        interactionsHelper.init(config, object, K3D);

        modelMatrix.set.apply(modelMatrix, config.model_matrix.data);

        object.position.set(-0.5, -0.5, 0);
        object.initialPosition = object.position.clone();
        object.updateMatrix();

        object.applyMatrix4(modelMatrix);

        object.updateMatrixWorld();

        return Promise.resolve(object);
    },

    update(config, changes, obj, K3D) {
        const resolvedChanges = {};

        if (typeof (changes.heights) !== 'undefined' && !changes.heights.timeSeries
            && obj.userData.heightsShape
            && changes.heights.shape[0] === obj.userData.heightsShape[0]
            && changes.heights.shape[1] === obj.userData.heightsShape[1]) {
            const positions = obj.geometry.attributes.position.array;
            const heights = changes.heights.data;

            for (let p = 0; p < heights.length; p++) {
                positions[p * 3 + 2] = heights[p];
            }
            obj.geometry.attributes.position.needsUpdate = true;

            if (obj.geometry.attributes.normal) {
                obj.geometry.computeVertexNormals();
            }

            obj.geometry.computeBoundingSphere();
            obj.geometry.computeBoundingBox();

            resolvedChanges.heights = null;
        }

        if (typeof (obj.geometry.attributes.uv) !== 'undefined') {
            const colorRange = currentValue(config, changes, 'color_range');

            if (typeof (changes.color_range) !== 'undefined' && !changes.color_range.timeSeries) {
                const { data: attribute } = currentValue(config, changes, 'attribute') || {};
                const uv = obj.geometry.attributes.uv.array;

                if (attribute && attribute.length === uv.length) {
                    for (let i = 0; i < uv.length; i++) {
                        uv[i] = scaleToColorRange(
                            attribute[i],
                            changes.color_range[0],
                            changes.color_range[1],
                        );
                    }
                    obj.geometry.attributes.uv.needsUpdate = true;

                    resolvedChanges.color_range = null;
                }
            }

            if (typeof (changes.attribute) !== 'undefined' && !changes.attribute.timeSeries && colorRange
                && changes.attribute.data.length === obj.geometry.attributes.uv.array.length) {
                const uv = obj.geometry.attributes.uv.array;

                for (let i = 0; i < uv.length; i++) {
                    uv[i] = scaleToColorRange(
                        changes.attribute.data[i],
                        colorRange[0],
                        colorRange[1],
                    );
                }
                obj.geometry.attributes.uv.needsUpdate = true;

                resolvedChanges.attribute = null;
            }

            if (typeof (changes.color_map) !== 'undefined' && !changes.color_map.timeSeries
                && obj.material.map) {
                obj.material.map.image = colorMapHelper.createCanvasGradient(changes.color_map.data, 1024, 1);
                obj.material.map.needsUpdate = true;

                resolvedChanges.color_map = null;
            }
        }

        if (typeof (changes.color) !== 'undefined' && !changes.color.timeSeries) {
            // the colormap variant pins the material colour to white - a no-op, same as create
            if (!obj.material.map && obj.material.color) {
                obj.material.color.set(changes.color);
            }
            resolvedChanges.color = null;
        }

        interactionsHelper.update(config, changes, resolvedChanges, obj);
        commonUpdate(config, changes, resolvedChanges, obj, K3D);

        if (areAllChangesResolve(changes, resolvedChanges)) {
            return Promise.resolve({ json: config, obj });
        }
        return false;
    },
};
