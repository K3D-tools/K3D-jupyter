const planeHelper = require('./helpers/planeGUI');

function clippingPlanesGUIProvider(K3D, clippingPlanesGUI) {
    function dispatch(planes) {
        K3D.parameters.clippingPlanes = planes;
        K3D.dispatch(K3D.events.PARAMETERS_CHANGE, {
            key: 'clipping_planes',
            value: planes,
        });
    }

    planeHelper.init(K3D, clippingPlanesGUI, K3D.parameters.clippingPlanes, 'clippingPlanes', dispatch);
}

module.exports = clippingPlanesGUIProvider;
