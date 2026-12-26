const timeSeries = require('../lib/timeSeries');

/**
 * Time of the plot: the current time, auto play and stepping through time series.
 * @memberof K3D.Core
 * @param {Object} self the K3D instance the methods are added to
 * @param {Object} context what the constructor shares with its parts
 */
module.exports = function timeApi(self, context) {
    const {
        world,
        GUI,
        dispatch,
        changeParameters,
    } = context;

    // of several views playing one plot a single one moves the time: the widget says which
    self.leadsTime = () => true;

    self.startAutoPlay = function () {
        timeSeries.startAutoPlay(self, changeParameters);
    };

    self.stopAutoPlay = function () {
        timeSeries.stopAutoPlay(self);
    };

    self.setFps = function (fps) {
        self.parameters.fps = fps;

        if (GUI.controls) {
            GUI.controls.controllersMap.fps.updateDisplay();
        }
    };

    self.setTimeSpeed = function (timeSpeed) {
        self.parameters.timeSpeed = timeSpeed;

        if (GUI.controls) {
            GUI.controls.controllersMap.timeSpeed.updateDisplay();
        }
    };

    self.getTimeSeriesInfo = function () {
        const info = timeSeries.getObjectsWithTimeSeriesAndMinMax(self);

        return {
            min: info.min,
            max: info.max,
            times: timeSeries.getTimeSeriesTimes(self),
        };
    };

    self.stepFrame = function (step) {
        const times = timeSeries.getTimeSeriesTimes(self);

        if (times.length === 0) {
            return self.parameters.time;
        }

        let nearest = 0;

        for (let i = 1; i < times.length; i++) {
            if (Math.abs(times[i] - self.parameters.time)
                < Math.abs(times[nearest] - self.parameters.time)) {
                nearest = i;
            }
        }

        const index = Math.min(Math.max(nearest + step, 0), times.length - 1);

        self.setTime(times[index]);

        return self.parameters.time;
    };

    self.setTimeInterpolation = function (timeInterpolation) {
        self.parameters.timeInterpolation = timeInterpolation;

        // Re-apply the current time so the change shows without waiting for the next tick.
        self.setTime(self.parameters.time);
    };

    /**
     * Put the camera where its animation has it at the current time
     * @memberof K3D.Core
     */
    self.applyCameraAnimation = function () {
        const camera = self.parameters.cameraAnimation;

        if (!camera || Object.keys(camera).length === 0) {
            return;
        }

        camera.timeSeries = true;

        const time = self.requestedTime === undefined ? self.parameters.time : self.requestedTime;
        const { json } = timeSeries.interpolateTimeSeries({ camera }, time, self.parameters.timeInterpolation);

        world.setupCamera(json.camera, null, true);
    };

    /**
     * Set time of the scene. Used by TimeSeries properties
     * @memberof K3D.Core
     * @public
     * @param {Number} time time in seconds
     */
    self.setTime = function (time) {
        const timeSeriesInfo = timeSeries.getObjectsWithTimeSeriesAndMinMax(self);

        self.requestedTime = time;
        self.parameters.time = Math.min(Math.max(time, timeSeriesInfo.min), timeSeriesInfo.max);

        const promises = timeSeriesInfo.objects.reduce((previousValue, obj) => {
            previousValue.push(self.reload(obj, null, true));

            return previousValue;
        }, []);

        self.applyCameraAnimation();

        if (GUI.controls) {
            GUI.controls.controllersMap.time.updateDisplay();
        }

        dispatch(self.events.TIME_CHANGE, self.parameters.time);

        return Promise.all(promises).then(() => self.refreshAfterObjectsChange(true));
    };
};
