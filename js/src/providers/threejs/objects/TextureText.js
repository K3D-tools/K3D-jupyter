const THREE = require('three');
const Fn = require('../helpers/Fn');

const { areAllChangesResolve, closestPowOfTwo, commonUpdate } = Fn;

/**
 * Loader strategy to handle Text object
 * @method Text
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @return {Object} 3D object ready to render
 */
module.exports = {
    create(config, K3D) {
        config.visible = typeof (config.visible) !== 'undefined' ? config.visible : true;
        config.color = typeof (config.color) !== 'undefined' ? config.color : 0xFFFFFF;
        config.font_size = typeof (config.font_size) !== 'undefined' ? config.font_size : 68;
        config.font_weight = typeof (config.font_weight) !== 'undefined' ? config.font_weight : 700;

        const { color } = config;
        const positions = config.position.data || config.position;

        // Setup font
        const fontFace = config.font_face || 'Courier New';
        const fontWeight = config.font_weight;
        const { maxTextureSize } = K3D.gpuInfo || {};
        const object = new THREE.Group();
        let i;

        for (i = 0; i < positions.length / 3; i++) {
            // Helper canvas
            const canvas = document.createElement('canvas');
            const context = canvas.getContext('2d');
            let fontSize = config.font_size;
            let text = Array.isArray(config.text) ? config.text[i] : config.text;
            text = text.split('\n');
            context.font = `${fontWeight} ${fontSize}px ${fontFace}`;

            let longestLineWidth = getLongestLineWidth(text, context);
            const lines = text.length > 1 ? fontSize * text.length : 0;

            // a text with nothing in it still needs a texture
            canvas.width = closestPowOfTwo(Math.max(longestLineWidth, lines, 1));

            // larger than a texture may be, it is drawn as large as fits
            if (canvas.width > maxTextureSize) {
                fontSize *= maxTextureSize / canvas.width;
                longestLineWidth *= maxTextureSize / canvas.width;
                canvas.width = maxTextureSize;
            }

            canvas.height = canvas.width;

            context.font = `${fontWeight} ${fontSize}px ${fontFace}`;
            context.textBaseline = 'top';
            context.fillStyle = colorToHex(color);
            context.lineWidth = 5;

            text.forEach((line, index) => {
                const x = (canvas.width - longestLineWidth) / 2;
                const y = (canvas.height - fontSize * text.length) / 2 + fontSize * index;

                context.strokeText(line, x, y);
                context.fillText(line, x, y);
            });

            object.add(getSprite(canvas));
        }

        placeSprites(object, config);
        Fn.applyModelMatrix(object, config.model_matrix);

        return Promise.resolve(object);
    },

    update(config, changes, obj, K3D) {
        const resolvedChanges = {};
        const keys = ['position', 'size'].filter((key) => Fn.hasChanged(changes, key));

        if (keys.length > 0) {
            // one sprite per text was decided in create()
            if (!placeSprites(obj, Fn.currentConfig(config, changes))) {
                return false;
            }

            keys.forEach((key) => {
                resolvedChanges[key] = null;
            });
        }

        commonUpdate(config, changes, resolvedChanges, obj, K3D);

        if (areAllChangesResolve(changes, resolvedChanges)) {
            return Promise.resolve({
                json: config,
                obj,
            });
        }
        return false;
    },
};

function getLongestLineWidth(lines, context) {
    return lines.reduce((longest, text) => {
        const metric = context.measureText(text);
        let height = 0;

        if (metric.actualBoundingBoxAscent && metric.actualBoundingBoxDescent) {
            height = metric.actualBoundingBoxAscent + metric.actualBoundingBoxDescent;
        }

        return Math.max(longest, height, metric.width);
    }, 0);
}

// false when there is another number of positions than sprites
function placeSprites(object, config) {
    const positions = Fn.given(config.position);
    const size = config.size || 1.0;

    if (positions === null || positions.length !== object.children.length * 3) {
        return false;
    }

    object.children.forEach((sprite, index) => {
        sprite.position.fromArray(positions, index * 3);
        sprite.scale.set(size, size, size);
    });
    object.updateMatrixWorld();

    return true;
}

function getSprite(canvas) {
    const texture = new THREE.Texture(canvas);
    const sprite = new THREE.Sprite(new THREE.SpriteMaterial({ map: texture }));

    texture.needsUpdate = true;
    // in the sprite's own space: its scale is the size of the text
    sprite.boundingBox = new THREE.Box3().setFromCenterAndSize(new THREE.Vector3(), new THREE.Vector3(1, 1, 1));

    return sprite;
}

function colorToHex(color) {
    color = parseInt(color, 10) + 0x1000000;

    return `#${color.toString(16)
        .substr(1)}`;
}
