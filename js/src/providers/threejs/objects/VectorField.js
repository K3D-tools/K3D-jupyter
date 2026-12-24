const THREE = require('three');
const { colorsToFloat32Array } = require('../../../core/lib/helpers/buffer');
const addArrows = require('../helpers/Arrows');
const Fn = require('../helpers/Fn');

const { areAllChangesResolve, commonUpdate } = Fn;

/**
 * Loader strategy to handle Vector Fields object
 * @method Vector
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 */
module.exports = {
    create(config, K3D) {
        config.visible = typeof (config.visible) !== 'undefined' ? config.visible : true;
        config.origin_color = typeof (config.origin_color) !== 'undefined' ? config.origin_color : 255;
        config.head_color = typeof (config.head_color) !== 'undefined' ? config.head_color : 255;
        config.use_head = typeof (config.use_head) !== 'undefined' ? config.use_head : true;
        config.head_size = config.head_size || 1.0;
        config.scale = config.scale || 1.0;
        config.line_width = config.line_width || 0.01;

        const is2D = config.vectors.shape.length === 3;
        const [length, height, width] = is2D ? [1, ...config.vectors.shape] : config.vectors.shape;
        const components = is2D ? 2 : 3;
        const count = width * height * length;
        const { data } = config.vectors;
        const scalar = config.scale / Math.max(width, height, length);
        const colors = Fn.perItem(config, 'colors', count * 2, 'vector_field');
        const origins = new Float64Array(count * 3);
        const vectors = new Float64Array(count * 3);

        for (let z = 0, i = 0; z < length; z++) {
            for (let y = 0; y < height; y++) {
                for (let x = 0; x < width; x++, i++) {
                    origins.set([x / width, y / height, z / length], i * 3);

                    for (let c = 0; c < components; c++) {
                        vectors[i * 3 + c] = (data[i * components + c] / 2) * scalar;
                    }
                }
            }
        }

        const object = new THREE.Group();

        object.onRemove = addArrows(object, K3D, {
            origins,
            vectors,
            colors: colors ? colorsToFloat32Array(colors) : Fn.getTwoColorsArray(
                new THREE.Color(config.origin_color),
                new THREE.Color(config.head_color),
                count * 2,
            ),
            useHead: config.use_head,
            headSize: config.head_size * scalar,
            lineWidth: config.line_width,
        });

        object.initialPosition = new THREE.Vector3(-0.5, -0.5, length === 1 ? 0 : -0.5);
        Fn.applyModelMatrix(object, config.model_matrix);

        return Promise.resolve(object);
    },

    update(config, changes, obj, K3D) {
        const resolvedChanges = {};

        commonUpdate(config, changes, resolvedChanges, obj, K3D);

        if (areAllChangesResolve(changes, resolvedChanges)) {
            return Promise.resolve({ json: config, obj });
        }
        return false;
    },
};
