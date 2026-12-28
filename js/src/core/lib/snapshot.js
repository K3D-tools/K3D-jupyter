const FileSaver = require('file-saver');
const fflate = require('fflate');
const requireJsSource = require('../../../node_modules/requirejs/require?raw');
const fflateJsSource = require('../../../node_modules/fflate/umd/index?raw');
const fileLoader = require('./helpers/fileLoader');
const templateStandalone = require('./snapshot_standalone').default;
const templateOnline = require('./snapshot_online').default;
const templateInline = require('./snapshot_inline').default;
const buffer = require('./helpers/buffer');

let sourceCode = window.k3dCompressed;
const scripts = document.getElementsByTagName('script');
let path;

if (typeof (sourceCode) === 'undefined') {
    sourceCode = '';

    for (let i = 0; i < scripts.length; i++) {
        // working in jupyter notebooks
        if (scripts[i].getAttribute('src')
            && scripts[i].getAttribute('src').includes('k3d')
            && scripts[i].getAttribute('src').includes('.js')) {
            path = scripts[i].getAttribute('src');
        }
    }

    // no script tag means the anywidget module (blob: URL) - the kernel delivers
    // the source over the comm later (window.k3dCompressed, read lazily in
    // getHTMLSnapshot), so probing the npm CDN here would only spam CORS errors
    if (typeof (path) !== 'undefined') {
        path = path.replaceAll('\\\\', '/').replaceAll('\\', '/');
        path = `${path.split('/').slice(0, -1).join('/')}/standalone.js`;

        try {
            fileLoader(path, (data) => {
                data = fflate.strToU8(data);
                sourceCode = buffer.arrayBufferToBase64(fflate.zlibSync(data));
            }, (error) => {
                console.error('K3D: Failed to load source code:', error.message);
                // Fallback to empty source code
                sourceCode = '';
            });
        } catch (e) {
            console.error('K3D: Failed to load source code:', e.message);
            // Fallback to empty source code
            sourceCode = '';
        }
    }
}

// a script as it can stand inside <script>, where the HTML parser reads it first
function inlineScript(code) {
    return (code || '').replace(/<(?=\/script|!--[\s\S]*<script)/gi, '\\x3C');
}

function getHTMLSnapshot(K3D, compressionLevel, type) {
    K3D.heavyOperationSync = true;

    // the anywidget module lives under a blob: URL - the script-path heuristic
    // cannot see it, so the kernel delivers the source through the comm instead
    if (window.k3dCompressed) {
        sourceCode = window.k3dCompressed;
    }

    const data = buffer.arrayBufferToBase64(K3D.getSnapshot(compressionLevel));
    let filecontent;
    const timestamp = new Date().toUTCString();

    type = type || K3D.parameters.snapshotType;

    // without the viewer's source a full file would be an empty page
    if (type === 'full' && !sourceCode) {
        console.warn('K3D: the viewer source is not here yet, the snapshot will load it from the network');
        type = 'online';
    }

    if (type === 'full') {
        filecontent = templateStandalone;
        filecontent = filecontent.split('[REQUIRE_JS]').join(requireJsSource);
        filecontent = filecontent.split('[FFLATE_JS]').join(fflateJsSource);
        filecontent = filecontent.split('[K3D_SOURCE]').join(sourceCode);
    } else if (type === 'online') {
        filecontent = templateOnline;
        filecontent = filecontent.split('[VERSION]').join(K3D.parameters.guiVersion);
    } else if (type === 'inline') {
        filecontent = templateInline;
        filecontent = filecontent.split('[ID]').join(Math.floor(Math.random() * 1e9));
        filecontent = filecontent.split('[HEIGHT]').join(K3D.parameters.height || 512);
        filecontent = filecontent.split('[VERSION]').join(K3D.parameters.guiVersion);
    }

    filecontent = filecontent.split('[DATA]').join(data);
    filecontent = filecontent.split('[TIMESTAMP]').join(timestamp);
    filecontent = filecontent.split('[ADDITIONAL]').join(inlineScript(K3D.parameters.additionalJsCode));

    return filecontent;
}

function handleFileSelect(K3D, evt) {
    const { files } = evt.dataTransfer;
    const HTMLSnapshotReader = new FileReader();
    const BinarySnapshotReader = new FileReader();
    const STLReader = new FileReader();

    evt.stopPropagation();
    evt.preventDefault();

    HTMLSnapshotReader.onload = function (event) {
        const snapshot = K3D.extractSnapshot(event.target.result);

        if (snapshot && snapshot[1]) {
            K3D.setSnapshot(snapshot[1]);
        } else {
            console.error('K3D: dropped HTML file does not contain a K3D snapshot');
        }
    };

    BinarySnapshotReader.onload = function (event) {
        // fflate needs a Uint8Array, not the raw ArrayBuffer the reader returns.
        K3D.setSnapshot(fflate.unzlibSync(new Uint8Array(event.target.result)));
    };

    STLReader.onload = function (event) {
        const stl = event.target.result;

        K3D.load({
            objects: [{
                // an id of its own: the panel, the registry and the snapshot key objects by it
                id: Date.now(),
                name: files[0].name,
                type: 'STL',
                model_matrix: {
                    data: [
                        1, 0, 0, 0,
                        0, 1, 0, 0,
                        0, 0, 1, 0,
                        0, 0, 0, 1],
                    shape: [4, 4],
                },
                binary: { data: new Uint8Array(stl), shape: [stl.byteLength] },
                visible: true,
                color: 0x0000ff,
                wireframe: false,
                flat_shading: false,
            }],
        });
    };

    if (files.length > 0) {
        if (files[0].name.substr(-4).toLowerCase() === 'html') {
            HTMLSnapshotReader.readAsText(files[0]);
            return;
        }

        if (files[0].name.substr(-3).toLowerCase() === 'stl') {
            STLReader.readAsArrayBuffer(files[0]);
            return;
        }

        BinarySnapshotReader.readAsArrayBuffer(files[0]);
    }
}

function handleDragOver(evt) {
    evt.stopPropagation();
    evt.preventDefault();
    evt.dataTransfer.dropEffect = 'copy';
}

function snapshotGUI(gui, K3D) {
    const obj = {
        snapshot() {
            // a file of its own whatever the plot embeds as: 'inline' is a fragment of a page
            let data = getHTMLSnapshot(K3D, 9, 'full');
            let filename = `K3D-snapshot-${Date.now()}.html`;

            if (K3D.parameters.name) {
                filename = `${K3D.parameters.name}.html`;
            }

            data = new Blob([data], { type: 'text/plain;charset=utf-8' });
            FileSaver.saveAs(data, filename);
        },
    };
    gui.add(obj, 'snapshot').name('Snapshot HTML');

    // Setup the dnd listeners.
    const targetDomNode = K3D.getWorld().targetDOMNode;

    targetDomNode.addEventListener('dragover', handleDragOver, false);
    const handleDrop = handleFileSelect.bind(null, K3D);

    targetDomNode.addEventListener('drop', handleDrop, false);

    return () => {
        targetDomNode.removeEventListener('dragover', handleDragOver, false);
        targetDomNode.removeEventListener('drop', handleDrop, false);
    };
}

module.exports = {
    snapshotGUI,
    getHTMLSnapshot,
};
