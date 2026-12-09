// The WebGPU gate: js/src is CommonJS, so webpack's exportsPresence never sees `THREE.X` - a name
// three.webgpu.js does not export is undefined at runtime and a GLSL material is a white object.
// Fails on THREE.* names missing from the build, on GLSL sources and on WebGL-only APIs.
const fs = require('fs');
const path = require('path');

const root = path.resolve(__dirname, '..');
const build = (f) => fs.readFileSync(path.join(root, 'node_modules/three/build', f), 'utf8');

function exportedNames(source) {
    const names = new Set();

    for (const m of source.matchAll(/export\s*\{([^}]*)\}/g)) {
        m[1].split(',').forEach((entry) => {
            const parts = entry.trim().split(/\s+as\s+/);
            const name = (parts[1] || parts[0]).trim();

            if (name) {
                names.add(name);
            }
        });
    }

    return names;
}

const exported = exportedNames(build('three.webgpu.js'));

exportedNames(build('three.core.js')).forEach((n) => exported.add(n));

// installed on the namespace by provider.js
const own = new Set(['STLLoader', 'CopyShader', 'TrackballControls', 'SliceControls', 'VolumeSidesControls',
    'OrbitControls', 'TransformControls']);
const forbidden = [
    [/\bShaderMaterial\b/, 'ShaderMaterial'],
    [/\bRawShaderMaterial\b/, 'RawShaderMaterial'],
    [/\bonBeforeCompile\b/, 'onBeforeCompile'],
    [/\bShaderChunk\b/, 'ShaderChunk'],
    [/\bUniformsLib\b/, 'UniformsLib'],
    [/\bUniformsUtils\b/, 'UniformsUtils'],
    [/\bWebGLRenderer\b/, 'WebGLRenderer'],
    [/\bWebGLRenderTarget\b/, 'WebGLRenderTarget'],
    [/\bgetContext\(\s*'webgl/, 'getContext(webgl)'],
    [/\bgl\.[A-Za-z]/, 'raw gl.*'],
    [/require\([^)]*\.glsl'\)/, '.glsl source'],
    [/from 'three-gpu-pathtracer'|require\('three-gpu-pathtracer'\)/, 'WebGL tracer root'],
];

// the closed list of backend-dependent code (plan P3): bootstrap and limits read the WebGL2
// fallback's context directly
const ALLOWED = {
    'src/providers/threejs/initializers/Renderer.js': ['raw gl.*'],
};

const problems = [];

function walk(dir) {
    // the entry's kind comes with the listing: a separate stat before the read is a check-then-use race
    fs.readdirSync(dir, { withFileTypes: true }).forEach((entry) => {
        const p = path.join(dir, entry.name);

        if (entry.isDirectory()) {
            walk(p);
            return;
        }

        const rel = path.relative(root, p).split(path.sep).join('/');

        if (p.endsWith('.glsl')) {
            problems.push(`${rel}: GLSL source file`);
            return;
        }

        if (!p.endsWith('.js')) {
            return;
        }

        const lines = fs.readFileSync(p, 'utf8').split(/\r?\n/);

        lines.forEach((line, i) => {
            // require paths (THREE.MeshLine.js) and jsdoc types are not namespace lookups
            const code = line.replace(/require\((['"])[^'"]*\1\)/g, '').replace(/\{THREE\.[^}]*\}/g, '');

            for (const m of code.matchAll(/\bTHREE\.([A-Za-z_][A-Za-z0-9_]*)/g)) {
                if (!exported.has(m[1]) && !own.has(m[1])) {
                    problems.push(`${rel}:${i + 1}: THREE.${m[1]} is not in three.webgpu.js`);
                }
            }

            // a comment naming the old API is history, not a use of it
            const live = code.replace(/\/\/.*$/, '').replace(/^\s*\*.*$/, '');

            forbidden.forEach(([re, label]) => {
                if (re.test(live) && !(ALLOWED[rel] || []).includes(label)) {
                    problems.push(`${rel}:${i + 1}: ${label}`);
                }
            });
        });
    });
}

walk(path.join(root, 'src'));

const byKind = {};

problems.forEach((p) => {
    const kind = p.replace(/^.*?: /, '');

    byKind[kind] = (byKind[kind] || 0) + 1;
});

if (process.argv.includes('--summary')) {
    Object.entries(byKind).sort((a, b) => b[1] - a[1]).forEach(([k, n]) => console.log(`${String(n).padStart(4)} ${k}`));
} else {
    problems.forEach((p) => console.log(p));
}

console.log(`${problems.length} problem(s)`);
process.exitCode = problems.length ? 1 : 0;
