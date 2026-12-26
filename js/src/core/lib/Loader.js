const validateAndPrepareObject = require('./helpers/objectValidator');
const _ = require('../../lodash');
const timeSeries = require('./timeSeries');
const { error } = require('./Error');
const { sectioned, sectionedChanges } = require('./helpers/sections');

/**
 * @method K3D.Loader
 * @description K3D objects objectProvider
 * @memberof K3D
 * @param {K3D.Core} K3D A K3D instance to load objects into
 * @param {Object} data K3D JSON with objects
 */
function loader(K3D, data) {
    let objectProvider;
    const objectsPromieses = [];
    let K3DObjectPromise;

    try {
        // a reload that setTime() asked for has its time: looking for it scans every object
        if (!data.atSetTime) {
            timeSeries.adoptRequestedTime(K3D, data.objects, data.changes);
        }

        data.objects.forEach((json, i) => {
            K3DObjectPromise = false;

            validateAndPrepareObject(K3D, json);

            objectProvider = json && K3D.Provider.Objects[json.type];

            if (typeof (objectProvider) === 'undefined') {
                error('Loader Error', `Unsupported object type ${json.type}`);
                return;
            }

            const interpolated = timeSeries.interpolateTimeSeries(
                json,
                K3D.parameters.time,
                K3D.parameters.timeInterpolation,
            );
            const requested = data.changes && data.changes[i];
            const changes = sectionedChanges(K3D, json, requested
                ? timeSeries.resolveChanges(requested, interpolated.json) : interpolated.changes);
            const config = sectioned(K3D, interpolated.json);

            if (objectProvider.update && !_.isEmpty(changes)) {
                const obj = K3D.getObjectById(interpolated.json.id);

                if (typeof (obj) !== 'undefined' && !(data.replaced && data.replaced.has(json.id))) {
                    // update() works on the values of this moment; the stored json keeps the series
                    const updated = objectProvider.update(config, changes, obj, K3D);

                    K3DObjectPromise = updated && updated.then((result) => ({ ...result, json }));
                }
            }

            if (!K3DObjectPromise) {
                Object.assign(config, changes);

                if (data.created) {
                    data.created.add(json.id);
                }

                const provider = objectProvider;

                // in a promise: a create() that throws loses its own object, not the whole load
                K3DObjectPromise = new Promise((resolve) => {
                    resolve(provider.create(config, K3D));
                })
                    .then((K3DObject) => {
                        K3DObject.visible = config.visible;

                        const objectNumber = K3D.addOrUpdateObject(json, K3DObject);

                        K3DObject.K3DIdentifier = json.id || (`K3DAutoIncrement_${objectNumber}`);
                        json.id = K3DObject.K3DIdentifier;

                        return { json, obj: K3DObject };
                    })
                    .catch((err) => {
                        error('Loader Error', `Object of type "${json.type}" was not loaded. ${err.message}`);

                        return null;
                    });
            }

            objectsPromieses.push(K3DObjectPromise);
        });

        return Promise.all(objectsPromieses);
    } catch (e) {
        error('Loader Error', `K3D Loader failed, please consult browser error console! ${e.message}`, false);
        throw e;
    }
}

module.exports = loader;
