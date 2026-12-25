// The DOM side of Text, Text2d and Label: one element per position, over the canvas.
const THREE = require('three');
let katex = require('katex');
const { hasChanged } = require('./Fn');
const { cameraModes } = require('../../../core/lib/cameraMode');

katex = katex.default || katex;

function colorToHex(color) {
    return `#${new THREE.Color(color).getHexString()}`;
}

function fill(domElement, config, text) {
    if (config.is_html) {
        domElement.innerHTML = text;
        domElement.style.pointerEvents = 'all';

        return;
    }

    // KaTeX throws on bad LaTeX, and create() runs before the promise exists: the exception
    // would come out of load() and take the whole batch with it
    try {
        domElement.innerHTML = katex.renderToString(text, { displayMode: true });
    } catch (error) {
        console.warn('K3D: KaTeX could not render', text, error.message);
        domElement.textContent = typeof (text) === 'string' ? text : '';
    }

    domElement.style.pointerEvents = 'none';
}

const textAt = (text, index) => (Array.isArray(text) ? text[index] : text);

module.exports = {
    /** Where on the overlay the 3D view is: volume_sides gives it the lower right quarter. */
    sceneViewport(world, K3D) {
        const { width, height } = world;

        return K3D.parameters.cameraMode === cameraModes.volumeSides ? {
            width: width / 2, height: height / 2, offsetX: width / 2, offsetY: height / 2,
        } : {
            width, height, offsetX: 0, offsetY: 0,
        };
    },

    createElements(config, text, count, world) {
        const color = colorToHex(config.color);
        const domElements = [];

        for (let i = 0; i < count; i++) {
            const domElement = document.createElement('div');

            fill(domElement, config, textAt(text, i));

            domElement.style.position = 'absolute';
            domElement.style.color = color;
            domElement.style.fontSize = `${config.size || 1}em`;

            if (config.label_box) {
                domElement.style.padding = '5px';
                domElement.style.border = `1px solid ${color}`;
                domElement.style.borderRadius = '10px';
            }

            world.overlayDOMNode.appendChild(domElement);
            domElements.push(domElement);
        }

        return domElements;
    },

    removeElements(domElements) {
        domElements.forEach((domElement) => domElement.remove());
        domElements.length = 0;
    },

    /**
     * Whether a label is on screen: hiding an object it belongs to (vectors) hides it too.
     */
    isShown(object, world) {
        for (let node = object; node && node !== world.K3DObjects; node = node.parent) {
            if (!node.visible) {
                return false;
            }
        }

        return true;
    },

    show(domElements, shown) {
        domElements.forEach((domElement) => {
            domElement.style.display = shown ? 'block' : 'none';
        });
    },

    /** The boxes are filled with the background of the plot, which can change at any time. */
    refreshBoxes(domElements, config, world) {
        if (config.label_box) {
            domElements.forEach((domElement) => {
                domElement.style.background = world.targetDOMNode.style.backgroundColor;
            });
        }
    },

    /**
     * Whether update() can keep the elements: there is one per label, decided in create().
     */
    sameCount(changes, obj, itemSize) {
        const count = obj.domElements.length;
        const position = changes.position && (changes.position.data || changes.position);

        return (!position || position.length / itemSize === count)
            && (!Array.isArray(changes.text) || changes.text.length === count);
    },

    updateText(config, changes, resolvedChanges, obj) {
        if (hasChanged(changes, 'text')) {
            obj.domElements.forEach((domElement, i) => fill(domElement, config, textAt(changes.text, i)));

            resolvedChanges.text = null;
        }
    },
};
