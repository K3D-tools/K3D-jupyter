const CopyPlugin = require('copy-webpack-plugin');
const path = require('path');
const fs = require('fs');
const version = require('./package.json').version;
const RequiredModulesPlugin = require('./tools/required_modules_plugin');

// grunt serve/watch: source maps referenced and copied to dist/; never in a published build
const dev = Boolean(process.env.K3D_DEV);

// Custom webpack loaders are generally the same for all webpack bundles, hence
// stored in a separate local variable.
const rules = [
    {
        test: /\.(png|jpg|gif|svg|eot|ttf|woff|woff2)$/,
        type: 'asset/inline',
    },
    {
        test: /\.txt$/,
        type: 'asset/source',
    },
    {
        resourceQuery: /raw/,
        type: 'asset/source',
    },
    {
        // three-mesh-bvh/src/webgpu re-exports one name from two star exports, an ESM error
        test: /node_modules[\\/]three-mesh-bvh[\\/]/,
        type: 'javascript/auto',
    },
    {
        // getFallbackWorker() fetches `new URL('./generateMeshBVH.bundled.worker.js',
        // import.meta.url)`. As an asset URL that puts `new URL("./", import.meta.url)` in the
        // runtime, run on load - and widget.mjs is imported from a blob: URL, against which no
        // relative URL resolves, so the module threw before a plot could draw (#587). K3D
        // replaces that method anyway (webgpuBackend.js); the worker chunk itself is the
        // worker parser's, which this leaves on.
        test: /node_modules[\\/]three-mesh-bvh[\\/]src[\\/]workers[\\/]GenerateMeshBVHWorker\.js$/,
        parser: { url: false },
    },
    {
        // the tracer probes `THREE.GPUTimer`, which three adds in r188, behind a guard
        test: /node_modules[\\/]three-gpu-pathtracer[\\/]/,
        parser: { exportsPresence: false },
    },
    {
        // pow() with a negative base, undefined in WGSL: NaN on some backends, black glass
        test: new RegExp([
            String.raw`node_modules[\\/]three-gpu-pathtracer[\\/]src[\\/]webgpu[\\/]`,
            String.raw`(nodes[\\/](utils|material)\.wgsl|compute[\\/]PathTracerMegaKernel)\.js$`,
        ].join('')),
        use: path.resolve(__dirname, 'tools/wgsl_pow_loader.js'),
    },
    {
        test: /\.css$/,
        use: [
            'style-loader',
            {
                loader: 'css-loader',
                // KaTeX ships each font as woff2/woff/ttf and all three would be inlined; woff2
                // alone covers every browser that has WebGL2, and it is first in every src list
                options: { url: { filter: (url) => !/\.(eot|ttf|woff)(\?.*)?$/.test(url) } },
            },
        ],
    },
];

// the dependency files the rules above patch by path: a rename upstream fails the build
const patched = () => new RequiredModulesPlugin([
    /node_modules[\\/]three-mesh-bvh[\\/]src[\\/]workers[\\/]GenerateMeshBVHWorker\.js$/,
    /node_modules[\\/]three-gpu-pathtracer[\\/]src[\\/]webgpu[\\/]nodes[\\/]utils\.wgsl\.js$/,
    /node_modules[\\/]three-gpu-pathtracer[\\/]src[\\/]webgpu[\\/]nodes[\\/]material\.wgsl\.js$/,
    /node_modules[\\/]three-gpu-pathtracer[\\/]src[\\/]webgpu[\\/]compute[\\/]PathTracerMegaKernel\.js$/,
]);

const mode = 'production';

// lil-gui 0.21 added an exports field whose `require` condition serves the UMD build, and its
// anonymous define() breaks the AMD loader standalone snapshots run on.
const resolve = {
    alias: {
        'lil-gui': path.resolve(__dirname, 'node_modules/lil-gui/dist/lil-gui.esm.js'),
        // js/src is CommonJS and three-gpu-pathtracer is ESM, so webpack resolved both export
        // conditions and shipped two complete, mutually incompatible copies of three.js - and of
        // three-mesh-bvh behind it. Two class hierarchies means every instanceof between the
        // raster path and the cinematic one is a coin toss, and users get a console warning
        // about it. Same reason as lil-gui above: name the build, end the ambiguity.
        // WebGPURenderer and TSL; its WebGL2 backend is the fallback, there is no WebGLRenderer
        three$: path.resolve(__dirname, 'node_modules/three/build/three.webgpu.js'),
        'three/webgpu$': path.resolve(__dirname, 'node_modules/three/build/three.webgpu.js'),
        'three/tsl$': path.resolve(__dirname, 'node_modules/three/build/three.tsl.js'),
        'three-mesh-bvh$': path.resolve(__dirname, 'node_modules/three-mesh-bvh/src/index.js'),
    },
};

module.exports = [
    { // anywidget front-end module - the whole Jupyter/Colab/VS Code widget layer
        entry: './src/anywidget.js',
        experiments: {
            outputModule: true,
        },
        output: {
            filename: 'widget.mjs',
            // the BVH worker is the one chunk; a fixed name is what lets the module ask the
            // kernel for it, and a second chunk would collide loudly here rather than silently
            chunkFilename: 'k3d-bvh-worker.mjs',
            path: `${__dirname}/../k3d/static`,
            library: {
                type: 'module',
            },
            publicPath: '',
        },
        mode,
        // hidden: the map is emitted for local debugging but the bundle stops pointing at it.
        // widget.mjs reaches the browser through the Jupyter comm, not from a URL, so a
        // sourceMappingURL in it can never resolve - every user who opens devtools on a plot
        // gets a 404 for a file the wheel does not even carry.
        devtool: dev ? 'source-map' : 'hidden-source-map',
        resolve,
        module: {
            rules,
        },
        plugins: [patched()],
    },
    { // standalone bundle - snapshots (full/online/inline), headless, docs
        entry: './src/standalone.js',
        output:
            {
                filename: 'standalone.js',
                chunkFilename: 'k3d-bvh-worker.js',
                path: `${__dirname}/../k3d/static`,
                library: 'k3d',
                libraryTarget: 'amd',
                publicPath: `https://unpkg.com/k3d@${version}/dist/`,
            },
        mode,
        // hidden as well, and the map is no longer published: it was 9.8 MB of a 13.9 MB npm
        // package - 71% - for a consumer nobody could name, and the worker chunk's own map was
        // never copied at all, so unpkg served a dangling reference beside it.
        devtool: dev ? 'source-map' : 'hidden-source-map',
        resolve,
        module: {
            rules,
        },
        plugins: [
            patched(),
            new CopyPlugin({
                patterns: [
                    { from: './src/core/lib/headless.html' },
                    { from: './src/core/lib/snapshot_standalone.txt' },
                    { from: './src/core/lib/snapshot_online.txt' },
                    { from: './src/core/lib/snapshot_inline.txt' },
                    { from: './node_modules/requirejs/require.js' },
                    { from: './node_modules/fflate/umd/index.js', to: 'fflate.js' },
                    { from: './src/core/lib/oidn/rt_hdr_alb_nrm.tza' },
                    { from: './src/core/lib/oidn/rt_hdr.tza' },
                    { from: './src/core/lib/oidn/LICENSE.txt', to: 'oidn-weights.LICENSE.txt' },
                ],
            }),
            // js/dist mirrors what npm publishes (unpkg serves standalone for the
            // online/inline snapshot templates) and what docs/source/conf.py copies
            {
                apply: (compiler) => {
                    compiler.hooks.afterEmit.tap('CopyBuildPlugin', () => {
                        const outputPath = compiler.options.output.path;
                        // development.html loads dist/, where devtools looks for the maps
                        const files = dev
                            ? ['standalone.js', 'standalone.js.map',
                                'k3d-bvh-worker.js', 'k3d-bvh-worker.js.map']
                            : ['standalone.js', 'k3d-bvh-worker.js'];
                        // the denoiser weights travel with either build
                        files.push('rt_hdr_alb_nrm.tza', 'rt_hdr.tza', 'oidn-weights.LICENSE.txt');
                        files.push('standalone.js.LICENSE.txt', 'k3d-bvh-worker.js.LICENSE.txt');
                        const targetDir = path.resolve(__dirname, 'dist');

                        if (!fs.existsSync(targetDir)) {
                            fs.mkdirSync(targetDir, { recursive: true });
                        }

                        files.forEach((file) => {
                            const src = path.join(outputPath, file);
                            if (fs.existsSync(src)) {
                                fs.copyFileSync(src, path.join(targetDir, file));
                            }
                        });
                    });
                },
            },
        ],
    },
];
