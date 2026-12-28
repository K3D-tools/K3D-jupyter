const FileSaver = require('file-saver');
const rasterizeHTML = require('rasterizehtml');

function getScreenshot(K3D, scale, onlyCanvas, opaque) {
    return new Promise((resolve, reject) => {
        const finalCanvas = document.createElement('canvas');
        const finalCanvasCtx = finalCanvas.getContext('2d');
        const htmlElementCanvas = document.createElement('canvas');
        const { clearColor } = K3D.parameters;
        const world = K3D.getWorld();
        let renderPromise;

        // the output resolution is the plot's own size times screenshot_scale, and nothing else:
        // the canvas backing store would bring the adaptive quality factor with it, which Canvas.js
        // lowers to hold minimum_fps, so a file would shrink because the last frames were slow, and
        // the display's pixel ratio would make the same plot produce different files on different
        // machines. With minimum_fps off, which is the default, this is what the canvas already is.
        const width = Math.max(1, Math.floor(world.width * scale));
        const height = Math.max(1, Math.floor(world.height * scale));

        finalCanvas.width = width;
        htmlElementCanvas.width = width;
        finalCanvas.height = height;
        htmlElementCanvas.height = height;

        K3D.heavyOperationAsync = true;
        K3D.labels = [];
        K3D.dispatch(K3D.events.BEFORE_RENDER);

        if (clearColor >= 0) {
            finalCanvasCtx.fillStyle = `rgb(${
                (clearColor & 0xff0000) >> 16},${
                (clearColor & 0x00ff00) >> 8},${
                clearColor & 0x0000ff})`;

            finalCanvasCtx.fillRect(0, 0, finalCanvas.width, finalCanvas.height);
        } else if (opaque) {
            // a format without alpha turns what is transparent black
            finalCanvasCtx.fillStyle = '#ffffff';
            finalCanvasCtx.fillRect(0, 0, finalCanvas.width, finalCanvas.height);
        }

        if (onlyCanvas) {
            renderPromise = Promise.resolve();
        } else {
            const styles = document.getElementsByTagName('style');
            let style = '';

            for (let i = 0; i < styles.length; i++) {
                style += styles[i].outerHTML;
            }

            // the bundle holds the woff2 fonts only, and the rasterizer fetches every url it sees
            style = style.replace(/,\s*url\((?!["']?data:)[^)]*\)\s*format\(["'](?:woff|truetype)["']\)/g, '');
            renderPromise = rasterizeHTML.drawHTML(
                `<style>body{margin:0;}</style>
                ${style}
                <div style="position:relative;overflow:hidden;width:${world.width}px;height:${world.height}px">
                ${world.overlayDOMNode.outerHTML}
                ${K3D.colorMapNode ? K3D.colorMapNode.outerHTML : ''}
                </div>`,
                htmlElementCanvas,
                {
                    // the layout is the plot's own, whatever the scale makes of the canvas
                    width: Math.max(world.width, width),
                    height: Math.max(world.height, height),
                    zoom: scale,
                },
            );
        }

        K3D.heavyOperationAsync = true;
        renderPromise.then((result) => {
            // a renderOffScreen rejection must reject the outer promise, or it never settles
            world.renderOffScreen(finalCanvas.width, finalCanvas.height).catch((e) => {
                K3D.heavyOperationAsync = false;
                reject(e);

                return null;
            }).then((arrays) => {
                if (arrays === null) {
                    return;
                }

                // the arrays run top-down, like the canvas
                arrays.forEach((array) => {
                    const imageData = new ImageData(array, finalCanvas.width, finalCanvas.height);
                    const canvas = document.createElement('canvas');
                    const ctx = canvas.getContext('2d');

                    canvas.width = imageData.width;
                    canvas.height = imageData.height;
                    ctx.putImageData(imageData, 0, 0);

                    finalCanvasCtx.drawImage(canvas, 0, 0, finalCanvas.width, finalCanvas.height);
                });

                if (result) {
                    finalCanvasCtx.drawImage(htmlElementCanvas, 0, 0);
                }

                K3D.heavyOperationAsync = false;
                resolve(finalCanvas);
            });
        }, (e) => {
            reject(e);
        });
    });
}

function screenshotGUI(gui, K3D) {
    const obj = {
        screenshot() {
            getScreenshot(K3D, K3D.parameters.screenshotScale).then((canvas) => {
                canvas.toBlob((blob) => {
                    let filename = `K3D-${Date.now()}.png`;

                    if (K3D.parameters.name) {
                        filename = `${K3D.parameters.name}.png`;
                    }

                    FileSaver.saveAs(blob, filename);
                });
            }, (e) => {
                console.error('Failed to render screenshot.', e);
            });
        },
    };

    gui.add(obj, 'screenshot').name('Screenshot');
}

module.exports = {
    screenshotGUI,
    getScreenshot,
};
