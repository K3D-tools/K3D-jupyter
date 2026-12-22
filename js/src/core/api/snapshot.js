const fflate = require('fflate');
const msgpack = require('../lib/helpers/msgpackCodec');
const _ = require('../../lodash');
const serialize = require('../lib/helpers/serialize');
const screenshot = require('../lib/screenshot');
const snapshot = require('../lib/snapshot');
const gltf = require('../lib/gltf');
const { base64ToArrayBuffer } = require('../lib/helpers/buffer');

/**
 * What leaves the plot: screenshots, HTML and binary snapshots, glTF.
 * @memberof K3D.Core
 * @param {Object} self the K3D instance the methods are added to
 * @param {Object} context what the constructor shares with its parts
 */
module.exports = function snapshotApi(self, context) {
    const { world } = context;

    /**
     * Get Screenshot
     * @memberof K3D.Core
     * @param {Number} scale
     * @param {boolean} onlyCanvas
     * @returns {Canvas|undefined}
     */
    self.getScreenshot = function (scale, onlyCanvas) {
        return screenshot.getScreenshot(this, scale, onlyCanvas);
    };

    /**
     * Get HTML snapshot
     * @memberof K3D.Core
     * @returns {String|undefined}
     */
    self.getHTMLSnapshot = function (compressionLevel) {
        return snapshot.getHTMLSnapshot(this, compressionLevel);
    };

    /**
     * Get scene geometry as a binary glTF
     * @memberof K3D.Core
     * @returns {Promise<ArrayBuffer>}
     */
    self.getGLTF = function () {
        return gltf.getGLTF(this);
    };

    /**
     * Get snapshot
     * @memberof K3D.Core
     * @returns {String|undefined}
     */
    self.getSnapshot = function (compressionLevel) {
        const chunkList = Object.keys(world.chunkList).reduce((p, k) => {
            const attributes = world.chunkList[k].attributes;

            p[k] = Object.keys(attributes).reduce((prev, key) => {
                prev[key] = serialize.serialize(attributes[key]);

                return prev;
            }, {});

            return p;
        }, {});

        const serializedObjects = _.values(world.ObjectsListJson).map((o) => Object.keys(o)
            .reduce((p, k) => {
                p[k] = serialize.serialize(o[k]);

                return p;
            }, {}));

        const plot = _.cloneDeep(self.parameters);
        plot.camera = self.getWorld().controls.getCameraArray();

        return fflate.zlibSync(
            msgpack.encode(
                {
                    objects: serializedObjects,
                    chunkList,
                    plot,
                },
            ),
            { level: compressionLevel },
        );
    };

    /**
     * Set snapshot
     * @memberof K3D.Core
     */
    self.setSnapshot = function (data) {
        try {
            if (typeof (data) === 'string') {
                data = fflate.unzlibSync(new Uint8Array(base64ToArrayBuffer(data)));
            }

            if (data instanceof Uint8Array) {
                data = msgpack.decode(data);
            }

            // "replacing the current scene" (user/snapshots.rst): whatever is on the plot goes
            Object.keys(world.ObjectsListJson).forEach((id) => {
                self.removeObject(parseInt(id, 10));
            });

            Object.keys(data.chunkList).forEach((k) => {
                const chunk = data.chunkList[k];
                world.chunkList[chunk.id] = {
                    attributes: Object.keys(chunk).reduce((prev, p) => {
                        prev[p] = serialize.deserialize(chunk[p]);
                        return prev;
                    }, {}),
                };
            });

            data.objects.forEach((o) => {
                Object.keys(o).forEach((k) => {
                    o[k] = serialize.deserialize(o[k]);
                });
            });

            const time = (data.plot || {}).time;

            return self.load({ objects: data.objects })
                // after the objects: setTime clamps to the range of the loaded time series,
                // and on an empty scene that range is [0, 0]
                .then(() => (typeof (time) === 'number' ? self.setTime(time) : null))
                .then(() => self.refreshAfterObjectsChange(false, true));
        } catch (error) {
            console.error('K3D: Failed to set snapshot:', error.message);
            throw new Error(`Invalid snapshot data: ${error.message}`);
        }
    };

    /**
     * Extract snapshot
     * @memberof K3D.Core
     * @param {String} data
     * @returns {Object|undefined}
     */
    self.extractSnapshot = function (data) {
        return data.match(/var data(?:_[^\s=']{1,64})? = '([^']*)';/mi);
    };
};
