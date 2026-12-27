/**
 * The rendered compass laid into the bottom-right corner of an empty picture, rows top-down.
 * @param {Uint8ClampedArray} pixels RGBA of the compass
 * @param {Object} compass width and height of it
 * @param {Number} width
 * @param {Number} height
 * @return {Uint8ClampedArray}
 */
module.exports = function compassLayer(pixels, compass, width, height) {
    const layer = new Uint8ClampedArray(width * height * 4);
    const top = height - compass.height;
    // what a picture smaller than the compass has no room for
    const cut = Math.max(compass.width - width, 0);

    for (let y = Math.max(-top, 0); y < compass.height; y++) {
        layer.set(
            pixels.subarray((y * compass.width + cut) * 4, (y + 1) * compass.width * 4),
            ((top + y + 1) * width - compass.width + cut) * 4,
        );
    }

    return layer;
};
