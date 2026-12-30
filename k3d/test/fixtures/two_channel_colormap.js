// node two_channel_colormap.js <repo>/js : a colormap of two attributes has a colour in every pixel
const path = require('path');

const { createCanvasGradient } = require(path.resolve(process.argv[2], 'src/core/lib/helpers/colorMap'));
const size = 1024;
let image;

global.document = {
    createElement: () => ({
        getContext: () => ({
            getImageData: (x, y, width, height) => ({ data: new Uint8ClampedArray(width * height * 4) }),
            putImageData: ({ data }) => { image = data; },
        }),
    }),
};

// red rises along the first attribute and green along the second, whatever the number of stops
[2, 3, 4, 8, 11, 14].forEach((stops) => {
    const colorMap = [];

    for (let i = 0; i < stops; i++) {
        for (let j = 0; j < stops; j++) {
            const [x, y] = [i / (stops - 1), j / (stops - 1)];

            colorMap.push(x, y, x, y, 0);
        }
    }

    createCanvasGradient(new Float32Array(colorMap), size, 2);

    let wrong = 0;

    for (let row = 0; row < size; row++) {
        for (let column = 0; column < size; column++) {
            const [r, g, b, a] = image.subarray((row * size + column) * 4);

            if (Math.abs(r - (column / size) * 255) > 1 || Math.abs(g - ((size - 1 - row) / size) * 255) > 1
                || b !== 0 || a !== 255) {
                wrong += 1;
            }
        }
    }

    console.log(`${wrong === 0 ? 'OK' : 'FAIL'} ${stops} x ${stops} stops: ${wrong} wrong pixels`);
});
