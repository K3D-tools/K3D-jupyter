function toColor(val) {
    if (val > 1.0) {
        val = 1.0;
    }

    if (val < 0.0) {
        val = 0.0;
    }

    return Math.round((val * 255));
}

function toStops(data, dim, channels) {
    const stops = [];

    for (let i = 0; i < data.length; i += dim + channels) {
        stops.push({ at: data[i], value: Array.from(data.slice(i + dim, i + dim + channels)) });
    }

    return stops.sort((a, b) => a.at - b.at);
}

/**
 * Opacity stops on the axis of the colormap. They are documented to run from 0 to 1, whatever
 * the colormap's own positions are; given on the colormap's axis (the default ramp, the editor)
 * they stay, and any others are stretched over it.
 */
function alignOpacity(stops, min, max) {
    const first = stops[0].at;
    const last = stops[stops.length - 1].at;
    const same = (a, b) => Math.abs(a - b) <= 1e-6 * Math.abs(max - min);
    const inside = (first > min || same(first, min)) && (last < max || same(last, max));
    let from = min;
    let to = max;

    if (same(first, min) && same(last, max)) {
        return stops;
    }

    if (first >= 0.0 && last <= 1.0) {
        from = 0.0;
        to = 1.0;
    } else if (!inside) {
        from = first;
        to = last;
    }

    if ((from === min && to === max) || from === to) {
        return stops;
    }

    return stops.map(({ at, value }) => ({ at: min + ((at - from) / (to - from)) * (max - min), value }));
}

/**
 * An opacity function as a flat list on the axis of a colormap, also a flat list.
 */
function opacityOnColorMap(opacity, colormap) {
    return alignOpacity(toStops(opacity, 1, 1), colormap[0], colormap[colormap.length - 4])
        .reduce((list, { at, value }) => list.concat(at, value), []);
}

/**
 * A colormap and an opacity function as one list of position, r, g, b, a. Stops sharing
 * a position are a step: the position comes twice, with the values left and right of it.
 */
function mergeColorMapWithOpacity(colormap, opacity, dim) {
    const colors = toStops(colormap, dim, 3);

    if (colors.length === 0) {
        return [];
    }

    const min = colors[0].at;
    const max = colors[colors.length - 1].at;
    // An empty array is truthy, and falling through leaves every stop without an alpha, which
    // interpolates into a 0 -> 1 ramp instead of staying opaque.
    const alphas = opacity && opacity.length > 0
        ? alignOpacity(toStops(opacity, 1, 1), min, max)
        : [{ at: min, value: [1.0] }, { at: max, value: [1.0] }];
    const keys = Array.from(new Set(colors.concat(alphas).map(({ at }) => at))).sort((a, b) => a - b);

    // what the stops hold at each key, left and right of it; 0 before the first stop, 1 past the last
    function sample(stops) {
        let next = 0;
        let previous = { at: keys[0], value: stops[0].value.map(() => 0.0) };

        return keys.map((key) => {
            if (next < stops.length && stops[next].at === key) {
                const left = stops[next].value;

                while (next < stops.length && stops[next].at === key) {
                    next += 1;
                }

                previous = { at: key, value: stops[next - 1].value };

                return [left, previous.value];
            }

            const end = next < stops.length
                ? stops[next] : { at: keys[keys.length - 1], value: stops[0].value.map(() => 1.0) };
            const t = (key - previous.at) / (end.at - previous.at);
            const value = previous.value.map((v, i) => v * (1 - t) + end.value[i] * t);

            previous = { at: key, value };

            return [value, value];
        });
    }

    const color = sample(colors);
    const alpha = sample(alphas);

    return keys.reduce((merged, key, i) => {
        merged.push(key, ...color[i][0], ...alpha[i][0]);

        if (color[i][0] !== color[i][1] || alpha[i][0] !== alpha[i][1]) {
            merged.push(key, ...color[i][1], ...alpha[i][1]);
        }

        return merged;
    }, []);
}

function createSVGGradient(svg, id, colormap, opacity, horizontal, reversed) {
    const svgNS = svg.namespaceURI;
    const grad = document.createElementNS(svgNS, 'linearGradient');

    if (svg.getElementById(id)) {
        svg.getElementById(id).remove();
    }

    grad.setAttribute('id', id);

    // reversed: the start of the colormap belongs at the far end, which is what a color_range
    // given high-to-low asks the shader for
    if (horizontal) {
        grad.setAttribute('x1', reversed ? '1' : '0');
        grad.setAttribute('x2', reversed ? '0' : '1');
        grad.setAttribute('y1', '0');
        grad.setAttribute('y2', '0');
    } else {
        grad.setAttribute('x1', '0');
        grad.setAttribute('x2', '0');
        grad.setAttribute('y1', reversed ? '0' : '1');
        grad.setAttribute('y2', reversed ? '1' : '0');
    }

    const data = mergeColorMapWithOpacity(colormap, opacity, 1);

    const min = data[0];
    const max = data[data.length - 5];

    for (let i = 0; i < data.length; i += 5) {
        const stop = document.createElementNS(svgNS, 'stop');
        const segment = data.slice(i, i + 5);

        stop.setAttribute('offset', ((segment[0] - min) / (max - min)).toString(10));
        stop.setAttribute('stop-color', `rgb(${
            toColor(segment[1])},${
            toColor(segment[2])},${
            toColor(segment[3])})`);
        stop.setAttribute('stop-opacity', segment[4]);
        grad.appendChild(stop);
    }

    const defs = svg.querySelector('defs')
        || svg.insertBefore(document.createElementNS(svgNS, 'defs'), svg.firstChild);

    return defs.appendChild(grad);
}

function createCanvasGradient1d(colorMap, size, opacityFunction) {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    let segment;
    let i;

    const merged = mergeColorMapWithOpacity(colorMap, opacityFunction, 1);
    canvas.height = 1;
    canvas.width = size;

    const grd = ctx.createLinearGradient(0, 0, canvas.width, canvas.height);
    const min = merged[0];
    const max = merged[merged.length - 5];

    for (i = 0; i < merged.length / 5; i++) {
        segment = merged.slice(i * 5, i * 5 + 5);

        grd.addColorStop(
            (segment[0] - min) / (max - min),
            `rgba(${
                toColor(segment[1])}, ${
                toColor(segment[2])}, ${
                toColor(segment[3])}, ${
                segment[4]
            })`,
        );
    }

    ctx.fillStyle = grd;
    ctx.fillRect(0, 0, canvas.width, canvas.height);

    return canvas;
}

function createCanvasGradient2d(colorMap, size) {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    canvas.height = size;
    canvas.width = size;
    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);

    // rounded edges, not sizes: neighbours share an edge, so no pixel between them is left out
    function drawRect(v1, v2, v3, v4, left, top, right, bottom) {
        const data = imageData.data;
        const sx = Math.round(left);
        const sy = Math.round(top);
        const w = Math.round(right) - sx;
        const h = Math.round(bottom) - sy;

        for (let y = sy; y < sy + h; y++) {
            const t1 = (y - sy) / h;

            const i1r = v1[2] * (1 - t1) + v4[2] * t1;
            const i1g = v1[3] * (1 - t1) + v4[3] * t1;
            const i1b = v1[4] * (1 - t1) + v4[4] * t1;

            const i2r = v2[2] * (1 - t1) + v3[2] * t1;
            const i2g = v2[3] * (1 - t1) + v3[3] * t1;
            const i2b = v2[4] * (1 - t1) + v3[4] * t1;

            for (let x = sx; x < sx + w; x++) {
                const t2 = (x - sx) / w;

                const r = i1r * (1 - t2) + i2r * t2;
                const g = i1g * (1 - t2) + i2g * t2;
                const b = i1b * (1 - t2) + i2b * t2;

                const ptr = ((size - 1 - y) * size + x) * 4;

                data[ptr] = r * 255;
                data[ptr + 1] = g * 255;
                data[ptr + 2] = b * 255;
                data[ptr + 3] = 255;
            }
        }
    }

    const cm = [];
    const tmp = Array.from(colorMap);
    while (tmp.length) cm.push(tmp.splice(0, 5));

    const v1 = Array.from(new Set(cm.map((v) => v[0])));
    const v2 = Array.from(new Set(cm.map((v) => v[1])));

    for (let x = 0; x < v1.length - 1; x++) {
        for (let y = 0; y < v2.length - 1; y++) {
            const c1 = cm.filter((v) => v[0] === v1[x] && v[1] === v2[y])[0];
            const c2 = cm.filter((v) => v[0] === v1[x + 1] && v[1] === v2[y])[0];
            const c3 = cm.filter((v) => v[0] === v1[x + 1] && v[1] === v2[y + 1])[0];
            const c4 = cm.filter((v) => v[0] === v1[x] && v[1] === v2[y + 1])[0];

            drawRect(
                c1,
                c2,
                c3,
                c4,
                v1[x] * size,
                v2[y] * size,
                v1[x + 1] * size,
                v2[y + 1] * size,
            );
        }
    }

    ctx.putImageData(imageData, 0, 0);

    // canvas.style = "position: absolute;";
    // document.body.append(canvas);
    return canvas;
}

function createCanvasGradient(colorMap, size, dim, opacityFunction) {
    if (dim === 1) {
        return createCanvasGradient1d(colorMap, size, opacityFunction);
    }

    if (dim === 2) {
        return createCanvasGradient2d(colorMap, size);
    }

    throw Error('Not supported');
}

function createCanvasColorList(values) {
    const canvas = document.createElement('canvas');
    const ctx = canvas.getContext('2d');
    let i;

    canvas.height = 1;
    canvas.width = 256;

    const imageData = ctx.getImageData(0, 0, canvas.width, canvas.height);

    for (i = 0; i < values.length; i++) {
        imageData.data[i * 4 + 3] = 0xff;
        imageData.data[i * 4] = (values[i] >> 16) & 0xff;
        imageData.data[i * 4 + 1] = (values[i] >> 8) & 0xff;
        imageData.data[i * 4 + 2] = values[i] & 0xff;
    }

    ctx.putImageData(imageData, 0, 0);

    return canvas;
}

module.exports = {
    createCanvasGradient,
    createCanvasColorList,
    createSVGGradient,
    mergeColorMapWithOpacity,
    opacityOnColorMap,
};
