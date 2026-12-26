const fflate = require('fflate');
const _ = require('../../../lodash');
const Float16Array = require('./float16Array');
const msgpack = require('./msgpackCodec');
const buffer = require('./buffer');
const { error } = require('../Error');

const typesToArray = {
    int8: Int8Array,
    int16: Int16Array,
    int32: Int32Array,
    uint8: Uint8Array,
    uint16: Uint16Array,
    uint32: Uint32Array,
    float16: Float16Array,
    float32: Float32Array,
    float64: Float64Array,
};

function isNumeric(n) {
    return !Number.isNaN(parseFloat(n)) && Number.isFinite(parseFloat(n));
}

// A decoded payload can be a view into the whole message rather than a buffer of its own, so
// its offset and length have to be honoured before it is reinterpreted as a typed array.
function exactBuffer(view) {
    if (view.byteOffset === 0 && view.byteLength === view.buffer.byteLength) {
        return view.buffer;
    }

    return view.buffer.slice(view.byteOffset, view.byteOffset + view.byteLength);
}

function deserializeArray(obj) {
    let data;

    if (typeof (obj.data) !== 'undefined') {
        return {
            data: new typesToArray[obj.dtype](exactBuffer(obj.data)),
            shape: obj.shape,
        };
    }
    if (typeof (obj.compressed_data) !== 'undefined') {
        data = new typesToArray[obj.dtype](
            exactBuffer(fflate.unzlibSync(new Uint8Array(exactBuffer(obj.compressed_data)))),
        );

        return {
            data,
            shape: obj.shape,
        };
    }
    return obj;
}

function serializeArray(obj) {
    let dtype;

    if (obj.data.constructor.name === 'DataView') {
        dtype = obj.dtype;
    } else {
        dtype = _.invert(typesToArray)[obj.data.constructor];
    }

    if (obj.compression_level && obj.compression_level > 0) {
        return {
            dtype,
            compressed_data: fflate.zlibSync(
                new Uint8Array(exactBuffer(obj.data)),
                { level: obj.compression_level },
            ),
            shape: obj.shape,
        };
    }
    return {
        dtype,
        data: obj.data,
        shape: obj.shape,
    };
}

function isTyped(data) {
    return ArrayBuffer.isView(data) || data instanceof ArrayBuffer;
}

function deserialize(obj, manager) {
    if (obj == null) {
        return null;
    }
    if (typeof (obj) === 'string' && obj.substring(0, 7) === 'base64_') {
        try {
            obj = msgpack.decode(buffer.base64ToArrayBuffer(obj.substring(7)));
        } catch (err) {
            error('K3D Error', `Failed to deserialize base64 data: ${err.message}`);
            throw new Error(`Invalid base64 data in serialization: ${err.message}`);
        }
    }
    if (typeof (obj) === 'string' || typeof (obj) === 'boolean') {
        return obj;
    }
    if (_.isNumber(obj)) { // plain number
        return obj;
    }
    // custom_data may hold a shape that is not one of an array
    if (typeof (obj.shape) !== 'undefined' && Object.hasOwn(typesToArray, obj.dtype)
        && (isTyped(obj.data) || isTyped(obj.compressed_data))) {
        // plain data
        return deserializeArray(obj);
    }
    if (Array.isArray(obj)) {
        return obj.reduce((p, v) => {
            p.push(deserialize(v, manager));

            return p;
        }, []);
    }
    // time series or dict; an empty dict has no frames and is not a series
    let timeSeries = Object.keys(obj).length > 0;
    const deserializedObj = Object.keys(obj).reduce((p, k) => {
        if (!isNumeric(k)) {
            timeSeries = false;
        }

        p[k] = deserialize(obj[k], manager);

        return p;
    }, {});

    if (timeSeries) {
        deserializedObj.timeSeries = true;
    }

    return deserializedObj;
}

function serialize(obj) {
    if (_.isNumber(obj)) {
        return obj;
    }
    if (typeof (obj) === 'string' || typeof (obj) === 'boolean') {
        return obj;
    }

    if (obj !== null) {
        if (isTyped(obj.data) && typeof (obj.shape) !== 'undefined') {
            // plain data
            return serializeArray(obj);
        }
        if (Array.isArray(obj)) {
            return obj.reduce((p, v) => {
                p.push(serialize(v));

                return p;
            }, []);
        }
        // time series or dict
        return Object.keys(obj).reduce((p, k) => {
            p[k] = serialize(obj[k]);

            return p;
        }, {});
    }
    return null;
}

module.exports = {
    deserialize,
    serialize,
};
