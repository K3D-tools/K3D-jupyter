// LinearFilter-equivalent trilinear sample of a [z, y, x] scalar grid at normalized coords
function trilinearSampler(data, shape) {
    const depth = shape[0];
    const height = shape[1];
    const width = shape[2];

    function at(x, y, z) {
        return data[z * width * height + y * width + x];
    }

    return function sample(u, v, w) {
        const x = Math.min(Math.max(u * width - 0.5, 0), width - 1);
        const y = Math.min(Math.max(v * height - 0.5, 0), height - 1);
        const z = Math.min(Math.max(w * depth - 0.5, 0), depth - 1);
        const x0 = Math.floor(x);
        const y0 = Math.floor(y);
        const z0 = Math.floor(z);
        const x1 = Math.min(x0 + 1, width - 1);
        const y1 = Math.min(y0 + 1, height - 1);
        const z1 = Math.min(z0 + 1, depth - 1);
        const fx = x - x0;
        const fy = y - y0;
        const fz = z - z0;

        const c00 = at(x0, y0, z0) * (1 - fx) + at(x1, y0, z0) * fx;
        const c10 = at(x0, y1, z0) * (1 - fx) + at(x1, y1, z0) * fx;
        const c01 = at(x0, y0, z1) * (1 - fx) + at(x1, y0, z1) * fx;
        const c11 = at(x0, y1, z1) * (1 - fx) + at(x1, y1, z1) * fx;

        return (c00 * (1 - fy) + c10 * fy) * (1 - fz) + (c01 * (1 - fy) + c11 * fy) * fz;
    };
}

module.exports = trilinearSampler;
