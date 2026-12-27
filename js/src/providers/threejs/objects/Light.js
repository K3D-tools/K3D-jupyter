const THREE = require('three');
const { RectAreaLightTexturesLib } = require('three/examples/jsm/lights/RectAreaLightTexturesLib.js');
const {
    areAllChangesResolve, applyModelMatrix, currentConfig, hasChanged, isResolved,
} = require('../helpers/Fn');

// RectAreaLight shades through linearly transformed cosines, whose lookup tables three keeps
// out of the core build: installed once, the first time an area light is made
let ltcInstalled = false;

function installLTC() {
    if (!ltcInstalled) {
        THREE.RectAreaLightNode.setLTC(RectAreaLightTexturesLib.init());
        ltcInstalled = true;
    }
}

function vector(value, fallback) {
    const data = value && value.data ? value.data : value;

    return data && data.length >= 3 ? new THREE.Vector3(data[0], data[1], data[2]) : fallback.clone();
}

function makeLight(config) {
    const color = typeof (config.color) !== 'undefined' ? config.color : 0xffffff;
    const intensity = typeof (config.intensity) !== 'undefined' ? config.intensity : 1.0;

    switch (config.light_type) {
        case 'spot':
            return new THREE.SpotLight(color, intensity);
        case 'directional':
            return new THREE.DirectionalLight(color, intensity);
        case 'area':
            installLTC();

            return new THREE.RectAreaLight(color, intensity);
        default:
            return new THREE.PointLight(color, intensity);
    }
}

// every field but the type, which decides the class, is set here: create() and update() share it
function applyConfig(object, config) {
    const { light } = object;
    const position = vector(config.position, new THREE.Vector3(0, 0, 1));
    const target = vector(config.target, new THREE.Vector3(0, 0, 0));

    light.color.setHex(typeof (config.color) !== 'undefined' ? config.color : 0xffffff);
    light.intensity = typeof (config.intensity) !== 'undefined' ? config.intensity : 1.0;
    light.position.copy(position);

    if (light.isPointLight || light.isSpotLight) {
        light.distance = config.distance || 0.0;
        light.decay = typeof (config.decay) !== 'undefined' ? config.decay : 2.0;
    }

    if (light.isSpotLight) {
        light.angle = THREE.MathUtils.degToRad(typeof (config.angle) !== 'undefined' ? config.angle : 30.0);
        light.penumbra = config.penumbra || 0.0;
        // read by the path tracer only: the size of the emitter
        light.radius = config.radius || 0.0;
    }

    if (light.isSpotLight || light.isDirectionalLight) {
        light.target.position.copy(target);
    }

    if (light.isRectAreaLight) {
        light.width = typeof (config.width) !== 'undefined' ? config.width : 1.0;
        light.height = typeof (config.height) !== 'undefined' ? config.height : 1.0;
        // a rect area light emits along its -z. Aimed in the object's own space: light.lookAt()
        // reads the target in the world's, through the matrix the object had before
        light.quaternion.setFromRotationMatrix(new THREE.Matrix4().lookAt(position, target, light.up));
        // read by the path tracer only
        light.isCircular = Boolean(config.circular);
    }

    light.visibleToCameraRays = Boolean(config.visible_to_camera);

    applyModelMatrix(object, config.model_matrix);
    object.updateMatrixWorld(true);
}

/**
 * Loader strategy to handle Light object
 * @method Light
 * @memberof K3D.Providers.ThreeJS.Objects
 * @param {Object} config all configurations params from JSON
 * @param {K3D}
 * @return {Object} 3D object ready to render
 */
module.exports = {
    create(config) {
        const object = new THREE.Group();
        const light = makeLight(config);

        object.light = light;
        object.add(light);

        // spot and directional lights aim at an object of their own, which has to be in the
        // graph for its matrix to follow the model matrix
        if (light.target) {
            object.add(light.target);
        }

        // found by the K3D-lit shaders' refresh (lighting.js), which walks K3DObjects for it
        object.k3dLight = true;

        applyConfig(object, config);

        return Promise.resolve(object);
    },

    update(config, changes, obj) {
        const resolvedChanges = {};

        // a different kind of light is a different class: rebuilt
        if (typeof (changes.light_type) !== 'undefined') {
            return false;
        }

        const fields = ['position', 'target', 'color', 'intensity', 'distance', 'decay', 'angle', 'penumbra',
            'radius', 'width', 'height', 'circular', 'visible_to_camera', 'model_matrix'];

        const merged = currentConfig(config, changes);

        if (!isResolved(merged, fields) || !isResolved(changes, fields)) {
            return false;
        }

        fields.forEach((key) => {
            if (hasChanged(changes, key)) {
                resolvedChanges[key] = null;
            }
        });

        applyConfig(obj, merged);

        if (areAllChangesResolve(changes, resolvedChanges)) {
            return Promise.resolve({ json: config, obj });
        }

        return false;
    },
};
