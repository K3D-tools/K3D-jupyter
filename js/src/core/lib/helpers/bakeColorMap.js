const THREE = require('three');
const colorMapHelper = require('./colorMap');

// the same 1024x1 gradient canvas the GPU paths sample, so baked colors match exactly
function colorMapSampler(colorMap, opacityFunction) {
    const canvas = colorMapHelper.createCanvasGradient(colorMap, 1024, 1, opacityFunction);
    const pixels = canvas.getContext('2d').getImageData(0, 0, 1024, 1).data;

    return function sample(t) {
        const i = Math.max(0, Math.min(1023, Math.round(t * 1023))) * 4;

        return [pixels[i] / 255.0, pixels[i + 1] / 255.0, pixels[i + 2] / 255.0, pixels[i + 3] / 255.0];
    };
}

// a colormap injected next to image maps is lost with onBeforeCompile: baked into the colours
function bakeInjectedColorMap(geometry, colorMap, opacityFunction) {
    const values = geometry.getAttribute('k3dColorMapValue');
    const sample = colorMapSampler(colorMap, opacityFunction);
    const existing = geometry.getAttribute('color');
    const itemSize = existing ? existing.itemSize : 3;
    const colors = new Float32Array(values.count * itemSize);

    for (let i = 0; i < values.count; i++) {
        const rgba = sample(values.getX(i));

        for (let c = 0; c < itemSize; c++) {
            const base = existing ? existing.array[i * itemSize + c] : 1.0;

            colors[i * itemSize + c] = c < 3 ? base * rgba[c] : base;
        }
    }

    // the raster object keeps its geometry; this shares every buffer but the colours
    const baked = new THREE.BufferGeometry();

    baked.index = geometry.index;
    Object.keys(geometry.attributes).forEach((name) => {
        baked.setAttribute(name, geometry.attributes[name]);
    });
    baked.setAttribute('color', new THREE.BufferAttribute(colors, itemSize));

    return baked;
}

module.exports = { colorMapSampler, bakeInjectedColorMap };
