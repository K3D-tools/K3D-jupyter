const LilGUI = require('lil-gui').GUI;
const screenshot = require('../lib/screenshot');
const snapshot = require('../lib/snapshot');
const gltf = require('../lib/gltf');
const resetCameraGUI = require('../lib/resetCamera');
const detachWindowGUI = require('../lib/detachWindow');
const fullscreen = require('../lib/fullscreen');
const { viewModeGUI } = require('../lib/viewMode');
const { cameraModeGUI } = require('../lib/cameraMode');
const { cameraUpAxisGUI } = require('../lib/cameraUpAxis');
const manipulate = require('../lib/manipulate');
const objectsGUIProvider = require('../lib/objectsGUIprovider');
const clippingPlanesGUIProvider = require('../lib/clippingPlanesGUIProvider');
const timeSeries = require('../lib/timeSeries');

/**
 * The lil-gui menu of the plot.
 * @memberof K3D.Core
 * @param {Object} self the K3D instance the methods are added to
 * @param {Object} context what the constructor shares with its parts
 */
module.exports = function menuApi(self, context) {
    const {
        world,
        GUI,
        currentWindow,
        shared,
        changeParameters,
    } = context;

    function initializeGUI() {
        self.gui = new LilGUI({
            width: 220, autoPlace: false, title: 'K3D panel',
        });

        shared.guiContainer.appendChild(self.gui.domElement);

        GUI.controls = self.gui.addFolder('Controls').close();
        GUI.objects = self.gui.addFolder('Objects').close();
        GUI.info = self.gui.addFolder('Info').close();

        screenshot.screenshotGUI(GUI.controls, self);
        shared.removeDropListeners = snapshot.snapshotGUI(GUI.controls, self);
        gltf.gltfGUI(GUI.controls, self);
        resetCameraGUI(GUI.controls, self);

        if (currentWindow === window) {
            detachWindowGUI(GUI.controls, self);

            if (fullscreen.isAvailable()) {
                // Keep the remover: initializeGUI runs again every time the menu is re-shown,
                // and the listener it installs sits on the main window and captures this
                // instance.
                shared.removeFullscreenListener = fullscreen.initialize(
                    world.targetDOMNode,
                    GUI.controls,
                    currentWindow,
                    self,
                );
            }
        }

        GUI.controls.add(self.parameters, 'cameraAutoFit').onChange((value) => {
            self.setCameraAutoFit(value);
            changeParameters.call(self, 'camera_auto_fit', value);
        });
        GUI.controls.add(self.parameters, 'gridAutoFit').onChange((value) => {
            self.setGridAutoFit(value);
            changeParameters.call(self, 'grid_auto_fit', value);
        });
        GUI.controls.add(self.parameters, 'gridVisible').onChange((value) => {
            self.setGridVisible(value);
            changeParameters.call(self, 'grid_visible', value);
        });
        GUI.controls.add(self.parameters, 'fpsMeter').onChange((value) => {
            self.setFpsMeter(value);
            changeParameters.call(self, 'fps_meter', value);
        });
        GUI.controls.add(self.parameters, 'depthPeels').step(1).min(0).max(16)
            .onChange((value) => {
                self.setDepthPeels(value);
                changeParameters.call(self, 'depth_peels', value);
            });
        GUI.controls.add(self.parameters, 'renderer', ['simple', 'advanced', 'cinematic']).listen()
            .onChange((value) => {
                self.setRenderer(value);
                // setRenderer can refuse the switch, so sync the surviving mode, not the requested one
                changeParameters.call(self, 'renderer', self.parameters.renderer);
            });
        // Python resolves catalog names to arrays, so the resolved value comes back as
        // an object - the wire dict carries the name for display. Arrays without one
        // show as 'custom'. Without a kernel nothing can resolve a catalog name, so a
        // standalone offers only what it can regenerate: the procedural presets, any
        // sideloaded maps (window.k3dEnvironments) and the map baked into the snapshot -
        // that one is kept aside, or switching away from it would lose the pixels.
        const bakedEnv = (self.parameters.environment && self.parameters.environment.data
            && self.parameters.environment.name) ? self.parameters.environment : null;
        const environmentOptions = (function () {
            const options = ['neutral', 'studio', 'outdoor'];

            if (self.parameters.standaloneGUI) {
                if (typeof (window) !== 'undefined' && window.k3dEnvironments) {
                    Object.keys(window.k3dEnvironments).forEach((name) => {
                        if (options.indexOf(name) === -1) {
                            options.push(name);
                        }
                    });
                }

                if (bakedEnv && options.indexOf(bakedEnv.name) === -1) {
                    options.push(bakedEnv.name);
                }
            } else {
                options.push(
                    'autoshop_01',
                    'brown_photostudio_02',
                    'burnt_warehouse',
                    'moonless_golf',
                    'venice_sunset',
                );
            }

            options.push('custom');

            return options;
        }());
        const environmentGUIName = function () {
            const env = self.parameters.environment;

            if (typeof (env) === 'string') {
                return env;
            }
            if (env && env.name && environmentOptions.indexOf(env.name) !== -1) {
                return env.name;
            }

            return 'custom';
        };
        const environmentProxy = { environment: environmentGUIName() };

        self.refreshEnvironmentGUI = function () {
            environmentProxy.environment = environmentGUIName();
        };

        const environmentControls = [];

        environmentControls.push(GUI.controls.add(environmentProxy, 'environment', environmentOptions)
            .listen()
            .onChange((value) => {
                if (value === 'custom') {
                    // a label for an array map, not a choice
                    self.refreshEnvironmentGUI();
                    return;
                }
                if (bakedEnv && value === bakedEnv.name) {
                    // back to the map baked into this snapshot
                    self.setEnvironment(bakedEnv);
                    changeParameters.call(self, 'environment', value);
                    return;
                }
                self.setEnvironment(value);
                changeParameters.call(self, 'environment', value);
            }));
        environmentControls.push(GUI.controls.add(self.parameters, 'environmentRotation')
            .step(0.01).min(0).max(2 * Math.PI)
            .listen()
            .onChange((value) => {
                self.setEnvironmentRotation(value);
                changeParameters.call(self, 'environment_rotation', value);
            }));
        const aoControls = [];

        aoControls.push(GUI.controls.add(self.parameters, 'aoRadius')
            .step(0.005).min(0.005).max(0.5)
            .listen()
            .onChange((value) => {
                self.setAORadius(value);
                changeParameters.call(self, 'ao_radius', value);
            }));
        aoControls.push(GUI.controls.add(self.parameters, 'aoStrength')
            .step(0.05).min(0).max(5)
            .listen()
            .onChange((value) => {
                self.setAOStrength(value);
                changeParameters.call(self, 'ao_strength', value);
            }));

        const cinematicControls = [];

        // slider max is an interactive comfort bound; the trait accepts more
        cinematicControls.push(GUI.controls.add(self.parameters, 'cinematicSamples')
            .step(1).min(1).max(1024)
            .listen()
            .onChange((value) => {
                self.setCinematicSamples(value);
                changeParameters.call(self, 'cinematic_samples', value);
            }));
        cinematicControls.push(GUI.controls.add(self.parameters, 'cinematicBounces')
            .step(1).min(1).max(16)
            .listen()
            .onChange((value) => {
                self.setCinematicBounces(value);
                changeParameters.call(self, 'cinematic_bounces', value);
            }));
        cinematicControls.push(GUI.controls.add(self.parameters, 'cinematicGlossyFilter')
            .step(0.05).min(0.0).max(1.0)
            .listen()
            .onChange((value) => {
                self.setCinematicGlossyFilter(value);
                changeParameters.call(self, 'cinematic_glossy_filter', value);
            }));
        // no maximum on either: both are lengths in scene units, and a scene is any size
        cinematicControls.push(GUI.controls.add(self.parameters, 'cinematicBokehSize')
            .min(0.0)
            .listen()
            .onChange((value) => {
                self.setCinematicBokehSize(value);
                changeParameters.call(self, 'cinematic_bokeh_size', value);
            }));
        cinematicControls.push(GUI.controls.add(self.parameters, 'cinematicFocusDistance')
            .min(0.0)
            .listen()
            .onChange((value) => {
                self.setCinematicFocusDistance(value);
                changeParameters.call(self, 'cinematic_focus_distance', value);
            }));
        cinematicControls.push(GUI.controls.add(self.parameters, 'cinematicApertureBlades')
            .step(1).min(0).max(16)
            .listen()
            .onChange((value) => {
                self.setCinematicApertureBlades(value);
                changeParameters.call(self, 'cinematic_aperture_blades', value);
            }));
        // deliberately not a plot parameter: this is an affordance for the person adjusting the
        // focus, not part of what the plot is, so it stays out of sync, snapshots and Python
        const focusHelperProxy = { focusHelper: false };

        cinematicControls.push(GUI.controls.add(focusHelperProxy, 'focusHelper')
            .name('focus helper')
            .onChange((value) => {
                self.getWorld().focusHelper = value;
                self.render();
            }));

        // One number rather than a switch beside a strength, the way cinematic_bokeh_size
        // already works: 0 is off and leaves the image as traced, 1 is the denoised image,
        // and between them the two are mixed.
        cinematicControls.push(GUI.controls.add(self.parameters, 'cinematicDenoise')
            .name('denoise')
            .step(0.05)
            .min(0.0)
            .max(1.0)
            .listen()
            .onChange((value) => {
                self.setCinematicDenoise(value);
                changeParameters.call(self, 'cinematic_denoise', value);
            }));

        self.refreshRendererGUI = function () {
            const mode = self.parameters.renderer;

            environmentControls.forEach((control) => {
                control.show(mode === 'advanced' || mode === 'cinematic');
            });
            aoControls.forEach((control) => {
                control.show(mode === 'advanced');
            });
            cinematicControls.forEach((control) => {
                control.show(mode === 'cinematic');
            });
        };
        self.refreshRendererGUI();
        GUI.controls.add(self.parameters, 'toneMapping', ['none', 'agx', 'aces']).listen()
            .onChange((value) => {
                self.setToneMapping(value);
                changeParameters.call(self, 'tone_mapping', value);
            });
        viewModeGUI(GUI.controls, self);
        cameraModeGUI(GUI.controls, self);
        cameraUpAxisGUI(GUI.controls, self);
        manipulate.manipulateGUI(GUI.controls, self, changeParameters);

        GUI.controls.add(self.parameters, 'cameraFov').step(0.1).min(1.0).max(179)
            .name('FOV')
            .onChange((value) => {
                self.setCameraFOV(value);
                changeParameters.call(self, 'camera_fov', value);
            });
        GUI.controls.add(self.parameters, 'voxelPaintColor').step(1).min(0).max(255)
            .name('voxelColor')
            .onChange(
                changeParameters.bind(self, 'voxel_paint_color'),
            );
        GUI.controls.add(self.parameters, 'lighting').step(0.01).min(0).max(4)
            .name('lighting')
            .onChange((value) => {
                self.setDirectionalLightingIntensity(value);
                changeParameters.call(self, 'lighting', value);
            });

        timeSeries.timeSeriesGUI(GUI.controls, self, changeParameters);

        GUI.clippingPlanes = GUI.controls.addFolder('Clipping planes').close();

        // Info box
        GUI.info.add(self.parameters, 'guiVersion').name('Js version:');
        GUI.info.controllers[0].$input.readOnly = true;

        if (self.parameters.backendVersion) {
            GUI.info.add({
                version: self.parameters.backendVersion,
            }, 'version').name('Python version:');
            GUI.info.controllers[1].$input.readOnly = true;
        }

        Object.keys(world.ObjectsListJson).forEach((id) => {
            objectsGUIProvider.update(self, world.ObjectsListJson[id], GUI.objects, null);
        });

        clippingPlanesGUIProvider(self, GUI.clippingPlanes);
        manipulate.refreshManipulateGUI(self, GUI);
        timeSeries.refreshTimeScale(self, GUI);
    }

    function destroyGUI() {
        if (!self.gui) {
            return;
        }

        shared.removeDropListeners();

        if (shared.removeFullscreenListener) {
            shared.removeFullscreenListener();
            shared.removeFullscreenListener = null;
        }

        Object.keys(self.gui_map || {}).forEach((id) => {
            const folder = self.gui_map[id];

            if (folder && folder.listenersId) {
                self.off(self.events.OBJECT_REMOVED, folder.listenersId);
            }
        });

        self.gui_map = {};
        self.gui_groups = {};
        self.gui_counts = {};
        self.gui.destroy();
        self.gui.domElement.remove();

        self.gui = null;
    }

    return { initializeGUI, destroyGUI };
};
