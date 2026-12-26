/**
 * The grid, the axes and their labels.
 * @memberof K3D.Core
 * @param {Object} self the K3D instance the methods are added to
 * @param {Object} context what the constructor shares with its parts
 */
module.exports = function gridApi(self, context) {
    const { GUI } = context;

    /**
     * Set axes labels of plot
     * @memberof K3D.Core
     * @param {String} axesLabel
     */
    self.setAxes = function (axesLabel) {
        self.parameters.axes = axesLabel;

        self.rebuildSceneData(true).then(() => {
            self.render();
        });
    };

    /**
     * Set axes helper of plot
     * @memberof K3D.Core
     * @param {Number} size
     */
    self.setAxesHelper = function (size) {
        self.parameters.axesHelper = size;

        self.rebuildSceneData(true).then(() => {
            self.render();
        });
    };

    /**
     * Set axes helper of plot
     * @memberof K3D.Core
     * @param {Number} size
     */
    self.setAxesHelperColors = function (colors) {
        self.parameters.axesHelperColors = colors;

        self.rebuildSceneData(true).then(() => {
            self.render();
        });
    };

    /**
     * Set grid auto fit mode of K3D
     * @memberof K3D.Core
     * @param {String} state
     */
    self.setGridAutoFit = function (state) {
        self.parameters.gridAutoFit = state;

        if (GUI.controls) {
            GUI.controls.controllers.forEach((controller) => {
                if (controller.property === 'gridAutoFit') {
                    controller.updateDisplay();
                }
            });
        }

        // switched off, it goes back to `grid`, or stays where it is when none was given
        if (!state || self.sceneDataOutdated()) {
            self.rebuildSceneData(!state).then(() => {
                self.refreshGrid();
                self.render();
            });
        }
    };

    /**
     * Set grid auto fit mode of K3D
     * @memberof K3D.Core
     * @param {String} state
     */
    self.setGridVisible = function (state) {
        self.parameters.gridVisible = state;

        if (GUI.controls) {
            GUI.controls.controllers.forEach((controller) => {
                if (controller.property === 'gridVisible') {
                    controller.updateDisplay();
                }
            });
        }

        // it does not follow the scene while hidden
        return Promise.resolve(state && self.fitSceneData()).then(() => {
            self.refreshGrid();
            self.render();
        });
    };

    /**
     * Set grid color of K3D
     * @memberof K3D.Core
     * @param {Number} color
     */
    self.setGridColor = function (color) {
        self.parameters.gridColor = color;

        // force: with grid_auto_fit off the grid block is skipped and the colour never arrives
        self.rebuildSceneData(true).then(() => {
            self.render();
        });
    };

    /**
     * Set labels color of K3D
     * @memberof K3D.Core
     * @param {Number} color
     */
    self.setLabelColor = function (color) {
        self.parameters.labelColor = color;
        self.rebuildSceneData(true).then(() => {
            self.render();
        });
    };

    /**
     * Set grid of K3D
     * @memberof K3D.Core
     * @param {Array} vectors
     */
    self.setGrid = function (vectors) {
        // set by the user, even if back to the default
        self.gridGiven = self.gridGiven || vectors.some((v, i) => v !== self.parameters.grid[i]);
        self.parameters.grid = vectors;

        self.rebuildSceneData(true).then(() => {
            self.refreshGrid();
            self.render();
        });
    };
};
