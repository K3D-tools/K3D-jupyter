const msgpack = require('./lib/helpers/msgpackCodec');
const { viewModes } = require('./lib/viewMode');
const { cameraUpAxisModes } = require('./lib/cameraUpAxis');
const _ = require('../lodash');
const { cameraModes } = require('./lib/cameraMode');
const serialize = require('./lib/helpers/serialize');
const manipulate = require('./lib/manipulate');

const Float16Array = require('./lib/helpers/float16Array');

const eventsApi = require('./api/events');
const menuApi = require('./api/menu');
const objectsApi = require('./api/objects');
const timeApi = require('./api/time');
const viewApi = require('./api/view');
const cameraApi = require('./api/camera');
const gridApi = require('./api/grid');
const renderingApi = require('./api/rendering');
const toolsApi = require('./api/tools');
const snapshotApi = require('./api/snapshot');

window.Float16Array = Float16Array;

/**
 * @constructor Core
 * @memberof K3D
 * @param {Object} provider provider that will be used by current instance
 * @param {Node} targetDOMNode a handler for a target DOM canvas node
 * @param {Object} parameters of plot
 */
function K3D(provider, targetDOMNode, parameters) {
    /**
     * Current K3D instance world
     * @private
     * @type {Object}
     * @name world
     * @memberof K3D.Core
     * @inner
     * @property {Node} targetDOMNode a handler for a target DOM canvas node
     * @property {Object} di an key-value hash of any external dependencies required
     */
    const self = this;

    // what more than one part of the instance writes
    const shared = {
        fpsMeter: null,
        guiContainer: null,
        listeners: {},
        // ids of what the constructor registers: part of the instance, never handed over
        internalListeners: new Set(),
        removeFullscreenListener: null,
    };
    const currentWindow = targetDOMNode.ownerDocument.defaultView
        || targetDOMNode.ownerDocument.parentWindow;
    const world = {
        ObjectsListJson: {},
        ObjectsById: {},
        chunkList: {},
        sections: new Map(),
        targetDOMNode,
        overlayDOMNode: null,
    };
    const GUI = {
        controls: null,
        objects: null,
    };

    require('../k3d.css');

    function dispatch(eventName, data) {
        if (!shared.listeners[eventName]) {
            return false;
        }

        Object.keys(shared.listeners[eventName]).forEach((key) => {
            shared.listeners[eventName][key](data);
        });

        return true;
    }

    function changeParameters(key, value) {
        dispatch(self.events.PARAMETERS_CHANGE, {
            key,
            value,
        });
    }

    if (!(this instanceof (K3D))) {
        return new K3D(provider, targetDOMNode, parameters);
    }

    if (typeof (provider) !== 'object') {
        throw new Error('Provider should be an object (a key-value map following convention)');
    }

    this.render = function (force) {
        world.render(force);
    };

    this.resizeHelper = function () {
        // out of the document it measures nothing; its size comes back with its place
        const away = self.keepDetached && !world.targetDOMNode.isConnected;

        if (!self.disabling && !away) {
            if (self.gui) {
                self.gui.domElement.parentNode.style['max-height'] = `${world.targetDOMNode.offsetHeight}px`;
            }

            self.Provider.Helpers.resizeListener(world);
            dispatch(self.events.RESIZED);
            self.render();
        }
    };

    world.overlayDOMNode = currentWindow.document.createElement('div');
    world.overlayDOMNode.style.cssText = [
        'position: absolute',
        'width: 100%',
        'height: 100%',
        'top: 0',
        'right: 0',
        'pointer-events: none',
        'overflow: hidden',
        'user-select: none',
        '-webkit-user-select: none',
    ].join(';');

    this.GUI = GUI;
    this.parameters = _.assignWith(
        {
            viewMode: viewModes.view,
            cameraMode: cameraModes.trackball,
            manipulateMode: manipulate.manipulateModes.translate,
            voxelPaintColor: 0,
            menuVisibility: true,
            cameraAutoFit: true,
            gridAutoFit: true,
            gridVisible: true,
            grid: [-1, -1, -1, 1, 1, 1],
            gridColor: 0xe6e6e6,
            labelColor: 0x444444,
            antialias: 1,
            // 'auto' takes WebGPU where the browser has it, else the WebGL2 backend of the same renderer
            backend: 'auto',
            logarithmicDepthBuffer: true,
            screenshotScale: 5.0,
            renderingSteps: 1,
            clearColor: 0xffffff,
            clippingPlanes: [],
            fpsMeter: false,
            lighting: 1.5,
            sliceViewerDirection: 'z',
            sliceViewerObjectId: -1,
            sliceViewerMaskObjectIds: [],
            colorbarObjectId: -1,
            colorbarScientific: false,
            fps: 25.0,
            time: 0.0,
            timeSpeed: 1.0,
            timeInterpolation: true,
            axes: ['x', 'y', 'z'],
            minimumFps: -1,
            cameraNoRotate: false,
            cameraNoZoom: false,
            cameraNoPan: false,
            cameraRotateSpeed: 1.0,
            cameraZoomSpeed: 1.2,
            cameraPanSpeed: 0.3,
            cameraDampingFactor: 0.0,
            name: null,
            cameraFov: 60.0,
            cameraUpAxis: cameraUpAxisModes.none,
            cameraAnimation: {},
            renderOnChange: true,
            axesHelper: 1.0,
            axesHelperColors: [0xff0000, 0x00ff00, 0x0000ff],
            depthPeels: 0,
            renderer: 'simple',
            environment: 'neutral',
            environmentRotation: 0.0,
            toneMapping: 'none',
            aoRadius: 0.07,
            aoStrength: 1.8,
            cinematicSamples: 64,
            cinematicBounces: 6,
            cinematicGlossyFilter: 0.25,
            cinematicSeed: null,
            cinematicDenoise: 0.0,
            cinematicBokehSize: 0.0,
            cinematicFocusDistance: 0.0,
            cinematicApertureBlades: 0,
            snapshotType: 'full',
            customData: null,
            additionalJsCode: '',
            hiddenObjectIds: [],
            guiVersion: require('../../package.json').version,
        },
        parameters || {},
        (objValue, srcValue) => (typeof (srcValue) === 'undefined' ? objValue : srcValue),
    );

    // the methods of the instance, by subject
    const context = {
        world,
        GUI,
        currentWindow,
        shared,
        dispatch,
        changeParameters,
    };

    eventsApi(self, context);
    Object.assign(context, menuApi(self, context));
    Object.assign(context, objectsApi(self, context));
    timeApi(self, context);
    viewApi(self, context);
    cameraApi(self, context);
    gridApi(self, context);
    renderingApi(self, context);
    toolsApi(self, context);
    snapshotApi(self, context);

    const { initializeGUI, destroyGUI, removeObjectFromScene } = context;

    this.dispatch = dispatch;

    /**
     * Stores give provider
     * @memberof K3D.Core
     * @type {Object}
     */
    this.Provider = provider;

    /**
     * Get access to Scene in current world
     * @memberof K3D.Core
     * @returns {Object|undefined} - should return the "scene" if provider uses such a thing
     */
    this.getScene = function () {
        return world.scene;
    };

    /**
     * Get access to the whole World
     * @memberof K3D.Core
     * @returns {Object|undefined} - should return the "world" if provider uses such a thing
     */
    this.getWorld = function () {
        return world;
    };

    /**
     * Destroy logic for current instance. Will remove listeners (browser and owned)
     * @memberof K3D.Core
     */
    this.disable = function () {
        // The autoplay loop reschedules itself through requestAnimationFrame, so it outlives the
        // instance and keeps driving setTime on a destroyed GUI and a lost GL context. Stop it
        // before the GUI goes away, since stopAutoPlay relabels its button.
        self.stopAutoPlay();

        // self: after a detach the caller holds a copy, and the parts of the instance read self
        self.disabling = true;
        this.disabling = true;
        destroyGUI();

        Object.keys(world.ObjectsListJson).forEach((K3DIdentifier) => {
            removeObjectFromScene(K3DIdentifier);
            delete world.ObjectsListJson[K3DIdentifier];
        });

        // Reachable from the Canvas initializer, before Scene defines cleanup.
        if (world.cleanup) {
            world.cleanup();
        }

        if (shared.fpsMeter) {
            shared.fpsMeter.domElement.remove();
            shared.fpsMeter = null;
        }

        shared.listeners = {};

        if (self.resizeObserver) {
            self.resizeObserver.disconnect();
        }

        // the device may be shared with other plots: the renderer frees its own resources only
        world.disposeGPU();
    };

    world.targetDOMNode.appendChild(world.overlayDOMNode);

    this.Provider.Initializers.Renderer.call(world, this);

    // settles once the GPU is up: WebGPURenderer initialises asynchronously
    this.ready = world.ready;
    this.Provider.Initializers.Setup.call(world, this);
    this.Provider.Initializers.Camera.call(world, this);
    this.Provider.Initializers.Canvas.call(world, this);
    this.Provider.Initializers.Scene.call(world, this);
    this.Provider.Initializers.Manipulate.call(world, this);

    this.resizeObserver = new ResizeObserver(() => {
        this.resizeHelper();
    });
    this.resizeObserver.observe(targetDOMNode);

    // load toolbars
    shared.guiContainer = currentWindow.document.createElement('div');
    shared.guiContainer.className = 'dg';
    shared.guiContainer.style.cssText = [
        'position: absolute',
        'top: 0',
        'color: black',
        'right: 0',
        'z-index: 16777271',
        `max-height: ${targetDOMNode.clientHeight}px`,
    ].join(';');
    world.targetDOMNode.appendChild(shared.guiContainer);

    if (self.parameters.menuVisibility) {
        initializeGUI();
    }

    this.resizeHelper();

    self.setScreenshotScale(self.parameters.screenshotScale);
    self.setClearColor(self.parameters.clearColor);
    self.setMenuVisibility(self.parameters.menuVisibility);
    self.setTime(self.parameters.time);
    self.setFps(self.parameters.fps);
    self.setTimeSpeed(self.parameters.timeSpeed);
    self.setAdditionalJsCode(self.parameters.additionalJsCode);
    self.setGridAutoFit(self.parameters.gridAutoFit);
    self.setGridVisible(self.parameters.gridVisible);
    self.setGrid(self.parameters.grid);
    self.setDepthPeels(self.parameters.depthPeels);
    self.setRenderer(self.parameters.renderer);
    self.setToneMapping(self.parameters.toneMapping);
    self.setCameraAutoFit(self.parameters.cameraAutoFit);
    self.setCameraDampingFactor(self.parameters.cameraDampingFactor);
    self.setCameraUpAxis(self.parameters.cameraUpAxis);
    self.setClippingPlanes(self.parameters.clippingPlanes);
    self.setSliceViewer(self.parameters.sliceViewerObjectId);
    self.setSliceViewerMaskObjects(self.parameters.sliceViewerMaskObjectIds);
    self.setSliceViewerDirection(self.parameters.sliceViewerDirection);
    self.setDirectionalLightingIntensity(self.parameters.lighting);
    self.setColorMapLegend(self.parameters.colorbarObjectId);
    self.setColorbarScientific(self.parameters.colorbarScientific);
    self.setRenderOnChange(self.parameters.renderOnChange);
    self.setCameraLock(
        self.parameters.cameraNoRotate,
        self.parameters.cameraNoZoom,
        self.parameters.cameraNoPan,
    );
    self.setCameraSpeeds(
        self.parameters.cameraRotateSpeed,
        self.parameters.cameraZoomSpeed,
        self.parameters.cameraPanSpeed,
    );
    self.setCameraFOV(self.parameters.cameraFov);
    self.setViewMode(self.parameters.viewMode);
    self.setHiddenObjectIds(self.parameters.hiddenObjectIds);
    self.setFpsMeter(self.parameters.fpsMeter);

    self.MsgpackCodec = msgpack.codec;
    self.msgpack = msgpack;
    self.serialize = serialize;

    self.render();

    Object.values(shared.listeners).forEach((byId) => {
        Object.keys(byId).forEach((id) => shared.internalListeners.add(id));
    });

    world.targetDOMNode.className += ' k3d-target';
}

K3D.prototype.events = {
    VIEW_MODE_CHANGE: 'viewModeChange',
    CAMERA_MODE_CHANGE: 'cameraModeChange',
    MANIPULATE_MODE_CHANGE: 'manipulateModeChange',
    RENDERED: 'rendered',
    BEFORE_RENDER: 'before_render',
    RESIZED: 'resized',
    CAMERA_CHANGE: 'cameraChange',
    OBJECT_LOADED: 'objectLoaded',
    OBJECT_REMOVED: 'objectRemoved',
    OBJECT_CHANGE: 'objectChange',
    OBJECT_HOVERED: 'objectHovered',
    OBJECT_CLICKED: 'objectClicked',
    PARAMETERS_CHANGE: 'parametersChange',
    // Not PARAMETERS_CHANGE: that one is written back to the model, so a time set from the
    // kernel would be echoed back. Fires per frame during playback, so listeners stay cheap.
    TIME_CHANGE: 'timeChange',
    AUTO_PLAY_CHANGE: 'autoPlayChange',
    VOXELS_CALLBACK: 'voxelsCallback',
    VOXELS_PAINTED: 'voxelsPainted',
    MOUSE_MOVE: 'mouseMove',
    MOUSE_CLICK: 'mouseClick',
    MOUSE_LEAVE: 'mouseLeave',
};

module.exports = K3D;
