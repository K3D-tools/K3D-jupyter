const _ = require('../../lodash');
const { cameraModes } = require('../lib/cameraMode');
const fullscreen = require('../lib/fullscreen');
const manipulate = require('../lib/manipulate');

/**
 * How the plot is shown and operated: modes, menu, fullscreen, the FPS meter.
 * @memberof K3D.Core
 * @param {Object} self the K3D instance the methods are added to
 * @param {Object} context what the constructor shares with its parts
 */
module.exports = function viewApi(self, context) {
    const {
        world,
        GUI,
        shared,
        dispatch,
        initializeGUI,
    } = context;

    self.setMinimumFps = function (fpsTarget) {
        self.parameters.minimumFps = fpsTarget;
    };

    self.setAdditionalJsCode = function (additionalJsCode) {
        self.parameters.additionalJsCode = additionalJsCode;
    };

    self.setFpsMeter = function (state) {
        let Stats;

        if (state) {
            if (shared.fpsMeter) {
                return;
            }

            Stats = require('stats.js');
            shared.fpsMeter = new Stats();

            shared.fpsMeter.dom.style.position = 'absolute';
            world.targetDOMNode.appendChild(shared.fpsMeter.dom);
            requestAnimationFrame(function loop() {
                if (shared.fpsMeter) {
                    shared.fpsMeter.update();
                    requestAnimationFrame(loop);
                }
            });
        } else if (shared.fpsMeter) {
            shared.fpsMeter.domElement.remove();
            shared.fpsMeter = null;
        }

        self.parameters.fpsMeter = state;

        if (GUI.controls) {
            GUI.controls.controllers.forEach((controller) => {
                if (controller.property === 'fpsMeter') {
                    controller.updateDisplay();
                }
            });
        }
    };

    self.setFullscreen = function (state) {
        if (state) {
            fullscreen.screenfull.request(world.targetDOMNode);
        } else {
            fullscreen.screenfull.exit();
        }
    };

    self.getFullscreen = function () {
        return fullscreen.screenfull.isFullscreen;
    };

    /**
     * Set view mode of K3D
     * @memberof K3D.Core
     * @param {String} mode
     */
    self.setViewMode = function (mode) {
        self.parameters.viewMode = mode;

        if (dispatch(self.events.VIEW_MODE_CHANGE, mode)) {
            self.render();
        }

        if (GUI.controls) {
            GUI.controls.controllers.forEach((controller) => {
                if (controller.property === 'viewMode') {
                    controller.updateDisplay();
                }
            });

            manipulate.refreshManipulateGUI(self, GUI);
        }

        world.targetDOMNode.style.cursor = 'auto';
    };

    /**
     * Set camera mode of K3D
     * @memberof K3D.Core
     * @param {String} mode
     */
    self.setCameraMode = function (mode) {
        if (typeof (_.invert(cameraModes)[mode]) === 'undefined') {
            mode = cameraModes.trackball;
        }

        self.parameters.cameraMode = mode;
        self.getWorld().changeControls();
        self.getWorld().setCameraToFitScene(true);

        dispatch(self.events.CAMERA_MODE_CHANGE, mode);
        self.render();

        if (GUI.controls) {
            GUI.controls.controllers.forEach((controller) => {
                if (controller.property === 'cameraMode') {
                    controller.updateDisplay();
                }
            });
        }
    };
    /**
     * Set manipulate mode of K3D
     * @memberof K3D.Core
     * @param {String} mode
     */
    self.setManipulateMode = function (mode) {
        self.parameters.manipulateMode = mode;

        if (dispatch(self.events.MANIPULATE_MODE_CHANGE, mode)) {
            self.render();
        }

        if (GUI.controls) {
            GUI.controls.controllers.forEach((controller) => {
                if (controller.property === 'manipulateMode') {
                    controller.updateDisplay();
                }
            });
        }
    };

    /**
     * Whether adding or updating an object draws a frame on its own. It has never had
     * anything to do with a render loop - K3D draws only when something changed.
     * @memberof K3D.Core
     * @param {Bool} flag
     */
    self.setRenderOnChange = function (flag) {
        self.parameters.renderOnChange = flag;
    };

    /**
     * @deprecated renamed to setRenderOnChange in 3.0.0
     * @memberof K3D.Core
     * @param {Bool} flag
     */
    self.setAutoRendering = function (flag) {
        self.setRenderOnChange(flag);
    };

    /**
     * Set menu visibility of K3D
     * @memberof K3D.Core
     * @param {Boolean} mode
     */
    self.setMenuVisibility = function (mode) {
        self.parameters.menuVisibility = mode;

        if (mode) {
            if (!self.gui) {
                initializeGUI();
            }
        } else if (self.gui) {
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
    };

    /**
     * Set name of plot
     * @memberof K3D.Core
     * @param {String} name
     */
    self.setName = function (name) {
        self.parameters.name = name;
    };

    /**
     * Set screenshot scale for K3D
     * @memberof K3D.Core
     * @param {Number} scale
     */
    self.setScreenshotScale = function (scale) {
        self.parameters.screenshotScale = scale;
    };

    /**
     * Set snapshot include param for K3D
     * @memberof K3D.Core
     * @param {String} state
     */
    self.setSnapshotType = function (state) {
        self.parameters.snapshotType = state;
    };
};
