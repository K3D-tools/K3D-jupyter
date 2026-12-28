const _ = require('../../lodash');

function detachWindowGUI(gui, K3D) {
    let newWindow;
    let intervalID;
    // K3D keeps its identity and takes over the methods of each new instance: this is the one alive
    let live = K3D;
    let keepDetached = false;
    const originalDom = K3D.getWorld().targetDOMNode;
    const detachedDom = document.createElement('div');
    const detachedDomText = 'K3D works in detached mode. Please close window or click on this text to attach it here.';

    function removeByTagName(DOM, tag) {
        const elements = DOM.getElementsByTagName(tag);

        while (elements[0]) {
            elements[0].parentNode.removeChild(elements[0]);
        }
    }

    function reinitializeK3D(DOM) {
        const world = K3D.getWorld();
        const newK3D = new K3D.constructor(K3D.Provider, DOM, K3D.parameters);
        // every object, not the scene's children: Text and Text2d are DOM overlays and were
        // never added to K3DObjects, so reading the scene dropped them on every detach
        const objects = Object.keys(world.ObjectsListJson).map((id) => world.ObjectsListJson[id]);

        const previousListeners = K3D.getListeners();
        const playing = live.autoPlayed;

        if (DOM !== originalDom) {
            keepDetached = Boolean(live.keepDetached);
        }

        K3D.disable();
        // before load: a VoxelsGroup carrying chunks_ids indexes this list while it builds
        if (world.chunkList) {
            newK3D.setChunkList(world.chunkList);
        }

        newK3D.load({ objects });
        newK3D.setCamera(K3D.getWorld().controls.getCameraArray());

        newK3D.adoptListeners(previousListeners);
        newK3D.leadsTime = K3D.leadsTime;
        newK3D.requestedTime = live.requestedTime;
        // the window is gone for good once closed, the page may put its node back
        newK3D.keepDetached = DOM === originalDom && keepDetached;

        _.assign(K3D, newK3D);
        live = newK3D;

        if (playing) {
            newK3D.startAutoPlay();
        }
    }

    function closeWindow() {
        clearInterval(intervalID);
        newWindow.close();
        newWindow = null;
    }

    function attach() {
        if (newWindow) {
            closeWindow();
            originalDom.removeChild(detachedDom);
            reinitializeK3D(originalDom);
        }
    }

    function checkWindow() {
        if (newWindow && newWindow.closed) {
            attach();
        }
    }

    detachedDom.className = 'detachedInfo';
    detachedDom.innerHTML = detachedDomText;

    detachedDom.style.cssText = [
        'cursor: pointer',
        'padding: 2em',
    ].join(';');

    const obj = {
        detachWidget() {
            newWindow = window.open('', '_blank', 'width=800,height=600,resizable=1');
            newWindow.document.body.innerHTML = require('./helpers/detachedWindowHtml');

            // copy css
            const styles = document.getElementsByTagName('style');

            for (let i = 0; i < styles.length; i++) {
                newWindow.document.body.appendChild(
                    styles[i].cloneNode(true),
                );
            }

            setTimeout(() => {
                reinitializeK3D(newWindow.document.getElementById('canvasTarget'));

                const { disable } = K3D;

                // the plot closed while its window is open takes the window with it
                K3D.disable = function () {
                    if (newWindow) {
                        closeWindow();
                    }

                    disable.call(K3D);
                };

                removeByTagName(originalDom, 'canvas');
                removeByTagName(originalDom, 'div');
                removeByTagName(originalDom, 'svg');

                originalDom.appendChild(detachedDom);
            }, 100);

            // unload is refused by the permissions policy of current browsers
            newWindow.opener.addEventListener('pagehide', () => {
                if (newWindow) {
                    newWindow.close();
                }
            }, false);

            intervalID = setInterval(checkWindow, 500);
        },
    };

    gui.add(obj, 'detachWidget').name('Detach widget');

    detachedDom.addEventListener('click', () => {
        attach();
    }, false);
}

module.exports = detachWindowGUI;
