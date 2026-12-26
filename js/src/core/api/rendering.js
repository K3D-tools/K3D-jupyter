const _ = require('../../lodash');
const clippingPlanesGUIProvider = require('../lib/clippingPlanesGUIProvider');
const { error: errorOverlay } = require('../lib/Error');

/**
 * How the plot is drawn: the renderer, its lighting and its cinematic parameters.
 * @memberof K3D.Core
 * @param {Object} self the K3D instance the methods are added to
 * @param {Object} context what the constructor shares with its parts
 */
module.exports = function renderingApi(self, context) {
    const {
        world,
        GUI,
        changeParameters,
        removeObjectFromScene,
    } = context;

    let prevDepthPeels = self.parameters.depthPeels;

    self.setDirectionalLightingIntensity = function (value) {
        self.parameters.lighting = Math.min(Math.max(value, 0.0), 4.0);
        self.getWorld().recalculateLights(self.parameters.lighting);
        self.render();

        if (GUI.controls) {
            GUI.controls.controllers.forEach((controller) => {
                if (controller.property === 'lighting') {
                    controller.updateDisplay();
                }
            });
        }
    };

    // The path tracer has no notion of a clipping plane - upstream's material does not mention
    // one - so honouring these would mean writing clipping into its shader. Saying so beats
    // dropping them without a word, which is what volume_slice already does in this renderer.
    function warnClippingUnsupported() {
        if (self.parameters.renderer === 'cinematic' && self.parameters.clippingPlanes.length > 0) {
            console.warn('K3D.cinematic: clipping_planes are not applied by the cinematic renderer '
                + '- use simple or advanced for a clipped view');
        }
    }

    self.setClippingPlanes = function (newPlanes) {
        const planes = _.cloneDeep(newPlanes);
        self.parameters.clippingPlanes.length = 0;

        planes.forEach((p) => {
            self.parameters.clippingPlanes.push(p);
        });

        warnClippingUnsupported();

        if (GUI.clippingPlanes) {
            clippingPlanesGUIProvider(self, GUI.clippingPlanes);
        }

        self.render();
    };

    /**
     * Set rendering steps of K3D
     * @memberof K3D.Core
     * @param {String} steps
     */
    self.setRenderingSteps = function (steps) {
        self.parameters.renderingSteps = steps;
    };
    /**
     * Set depth peels count of K3D
     * @memberof K3D.Core
     * @param {Number} count
     */
    self.setDepthPeels = function (count) {
        const objectsPromieses = [];

        self.parameters.depthPeels = count;

        if (GUI.controls) {
            GUI.controls.controllers.forEach((controller) => {
                if (controller.property === 'depthPeels') {
                    controller.updateDisplay();
                }
            });
        }

        if ((prevDepthPeels === 0 && count > 0)
            || (prevDepthPeels > 0 && count === 0)) {
            _.values(world.ObjectsListJson).forEach((json) => {
                // blending and the peel shader hook are chosen when the material is built, so
                // every object has to be built again. Dropping it from the scene first is what
                // makes that happen: the loader updates in place whenever it still finds the
                // object and has any change to apply, and a time series always has one.
                try {
                    removeObjectFromScene(json.id);
                } catch (e) {
                    // nothing
                }

                objectsPromieses.push(self.reload(json, null));
            });
        }

        prevDepthPeels = count;

        return Promise.all(objectsPromieses).then(() => {
            self.render();
        });
    };

    /**
     * Set renderer mode of K3D
     * @memberof K3D.Core
     * @param {String} mode 'simple' or 'advanced'
     */
    self.setRenderer = function (mode) {
        if (mode !== 'simple' && mode !== 'advanced' && mode !== 'cinematic') {
            // this travels in snapshots between versions, so an unknown value degrades
            console.warn(`K3D: unknown renderer "${mode}", falling back to "simple"`);
            mode = 'simple';
        }

        // an unsupported path tracer is refused, never downgraded to another mode; a snapshot
        // already in cinematic has no previous mode to keep, so render() reports the failure
        if (mode === 'cinematic' && self.parameters.renderer !== 'cinematic') {
            const reason = world.cinematicUnsupportedReason
                ? world.cinematicUnsupportedReason()
                : 'the current provider has no cinematic backend';

            if (reason !== null) {
                errorOverlay('Cinematic Error', `The cinematic renderer cannot start: ${reason}.`, false);
                changeParameters('renderer', self.parameters.renderer);

                if (self.refreshRendererGUI) {
                    self.refreshRendererGUI();
                }

                return;
            }
        }

        self.parameters.renderer = mode;
        warnClippingUnsupported();

        if (self.refreshRendererGUI) {
            self.refreshRendererGUI();
        }

        world.applyRendererMode(self);
        self.render();
    };

    /**
     * Set environment of K3D
     * @memberof K3D.Core
     * @param {String|Object} environment preset name or an equirect array
     */
    self.setEnvironment = function (environment) {
        self.parameters.environment = environment;

        if (self.refreshEnvironmentGUI) {
            self.refreshEnvironmentGUI();
        }

        world.applyRendererMode(self);
        self.render();
    };

    /**
     * Set environment rotation of K3D
     * @memberof K3D.Core
     * @param {Number} rotation around the up axis, radians
     */
    self.setEnvironmentRotation = function (rotation) {
        self.parameters.environmentRotation = rotation;
        world.applyRendererMode(self);
        self.render();
    };

    /**
     * Set ambient occlusion radius (fraction of the scene diagonal)
     * @memberof K3D.Core
     * @param {Number} radius
     */
    self.setAORadius = function (radius) {
        self.parameters.aoRadius = radius;
        self.render();
    };

    /**
     * Set ambient occlusion strength (shadow-deepening exponent)
     * @memberof K3D.Core
     * @param {Number} strength
     */
    self.setAOStrength = function (strength) {
        self.parameters.aoStrength = strength;
        self.render();
    };

    /**
     * Set the sample budget of the cinematic renderer (screenshot/headless)
     * @memberof K3D.Core
     * @param {Number} samples
     */
    self.setCinematicSamples = function (samples) {
        self.parameters.cinematicSamples = samples;
        self.render();
    };

    /**
     * Set the light bounce count of the cinematic renderer
     * @memberof K3D.Core
     * @param {Number} bounces
     */
    self.setCinematicBounces = function (bounces) {
        self.parameters.cinematicBounces = bounces;
        self.render();
    };

    /**
     * Set how strongly the cinematic renderer widens glossy lobes after a rough bounce
     * @memberof K3D.Core
     * @param {Number} factor 0 leaves them sharp
     */
    self.setCinematicGlossyFilter = function (factor) {
        self.parameters.cinematicGlossyFilter = factor;
        self.render();
    };

    /**
     * Pin or free the noise of the cinematic renderer
     * @memberof K3D.Core
     * @param {Number|null} seed null draws fresh noise each accumulation; an integer makes it repeatable
     */
    self.setCinematicSeed = function (seed) {
        self.parameters.cinematicSeed = seed === undefined ? null : seed;
        self.render();
    };

    /**
     * Set how much of the denoised image the cinematic renderer shows
     * @memberof K3D.Core
     * @param {Number} strength 0 is off, 1 (or more) the denoised image, between them a mix
     */
    self.setCinematicDenoise = function (strength) {
        self.parameters.cinematicDenoise = strength;

        // a slider drag must not trace a sample and denoise again on every step
        if (world.recomposeCinematic && world.recomposeCinematic()) {
            return;
        }

        self.render();
    };

    /**
     * Set the aperture of the cinematic renderer's lens
     * @memberof K3D.Core
     * @param {Number} size diameter in scene units; 0 is a pinhole, everything in focus
     */
    self.setCinematicBokehSize = function (size) {
        self.parameters.cinematicBokehSize = size;
        self.render();
    };

    /**
     * Set how far in front of the camera the cinematic renderer focuses
     * @memberof K3D.Core
     * @param {Number} distance in scene units; 0 focuses on the camera's own target
     */
    self.setCinematicFocusDistance = function (distance) {
        self.parameters.cinematicFocusDistance = distance;
        self.render();
    };

    /**
     * Set the shape of the cinematic renderer's iris
     * @memberof K3D.Core
     * @param {Number} blades 0 is a circle; 3 or more gives an aperture of that many sides
     */
    self.setCinematicApertureBlades = function (blades) {
        self.parameters.cinematicApertureBlades = blades;
        self.render();
    };

    /**
     * Set tone mapping of K3D
     * @memberof K3D.Core
     * @param {String} name 'none', 'agx' or 'aces'
     */
    self.setToneMapping = function (name) {
        if (name !== 'none' && name !== 'agx' && name !== 'aces') {
            console.warn(`K3D: unknown tone_mapping "${name}", falling back to "none"`);
            name = 'none';
        }

        self.parameters.toneMapping = name;
        world.applyToneMapping(name);
        self.render();
    };

    /**
     * Set clear color in renderer
     * @memberof K3D.Core
     * @param color {Number}
     */
    self.setClearColor = function (color) {
        self.parameters.clearColor = color;

        if (color >= 0) {
            const newColor = parseInt(color, 10) + 0x1000000;
            world.targetDOMNode.style.backgroundColor = `#${newColor.toString(16).substr(1)}`;
        } else {
            world.targetDOMNode.style.backgroundColor = '#fff';
        }
    };
};
