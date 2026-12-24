const THREE = require('three');
const { colorsToFloat32Array } = require('../../../core/lib/helpers/buffer');
const addArrows = require('../helpers/Arrows');
const Text = require('./Text');
const Fn = require('../helpers/Fn');

const { commonUpdate } = Fn;
const { areAllChangesResolve } = Fn;

/**
 * Loader strategy to handle Vectors  object
 * @method Vector
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @param {K3D}
 */
module.exports = {
    create(config, K3D) {
        config.visible = typeof (config.visible) !== 'undefined' ? config.visible : true;
        config.origin_color = typeof (config.origin_color) !== 'undefined'
            ? config.origin_color : Fn.baseColor(config, ['colors'], 255);
        config.head_color = typeof (config.head_color) !== 'undefined'
            ? config.head_color : Fn.baseColor(config, ['colors'], 255);
        config.use_head = typeof (config.use_head) !== 'undefined' ? config.use_head : true;
        config.head_size = config.head_size || 1.0;
        config.line_width = config.line_width || 0.01;

        const originColor = new THREE.Color(config.origin_color);
        const headColor = new THREE.Color(config.head_color);
        const vectors = config.vectors.data;
        const origins = config.origins.data;
        const { labels } = config;
        const object = new THREE.Group();
        const labelsObjects = [];

        if (vectors.length !== origins.length) {
            return Promise.reject(new Error('vectors and origins should have the same length'));
        }

        const colors = Fn.perItem(config, 'colors', (vectors.length / 3) * 2, 'vectors');
        const removeArrows = addArrows(object, K3D, {
            origins,
            vectors,
            // colours multiply origin_color and head_color, pair by pair
            colors: colors ? tintPairs(colorsToFloat32Array(colors), originColor, headColor)
                : Fn.getTwoColorsArray(originColor, headColor, (vectors.length / 3) * 2),
            useHead: config.use_head,
            headSize: config.head_size,
            lineWidth: config.line_width,
        });

        for (let i = 0; labels && i < vectors.length; i += 3) {
            if (labels[i / 3]) {
                const center = [0, 1, 2].map((c) => origins[i + c] + vectors[i + c] / 2);

                labelsObjects.push(createText(labels[i / 3], center, config.label_size, K3D));
            }
        }

        Fn.applyModelMatrix(object, config.model_matrix);

        return Promise.all(labelsObjects).then((texts) => {
            texts.forEach((text) => {
                object.add(text);
            });

            object.onRemove = function () {
                texts.forEach((text) => {
                    text.onRemove();
                });

                removeArrows();
            };

            return object;
        });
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

function tintPairs(colors, originColor, headColor) {
    for (let i = 0; i < colors.length; i += 6) {
        colors[i] *= originColor.r;
        colors[i + 1] *= originColor.g;
        colors[i + 2] *= originColor.b;
        colors[i + 3] *= headColor.r;
        colors[i + 4] *= headColor.g;
        colors[i + 5] *= headColor.b;
    }

    return colors;
}

function createText(text, position, labelSize, K3D) {
    const textConfig = {
        position,
        // reference_point, the name Text reads: camelCase here silently fell back to 'lb'
        reference_point: 'cb',
        text,
        size: labelSize,
    };

    return Text.create(textConfig, K3D);
}
