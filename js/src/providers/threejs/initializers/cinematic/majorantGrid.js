// The medium's local majorant: for every macrocell of the volume, the largest extinction any
// point inside it can have. Delta tracking then steps at the density in front of the ray instead
// of the density of the box's single densest voxel, and a cell of air is crossed in one step
// rather than a thousand. The reduction runs on the GPU, where the volume already is; the
// transfer function is applied to the per-cell value range on the CPU, so a transfer function
// edit reuses the reduction.
/* eslint-disable max-classes-per-file */
const THREE = require('three');
const { wgslTagFn } = require('three-mesh-bvh/webgpu');
const { ComputeKernel } = require('three-gpu-pathtracer/src/webgpu/compute/ComputeKernel.js');

const {
    storage, globalId, uniform, texture3D,
} = THREE.TSL;

// voxels per macrocell edge
const CELL_SIZE = 8;
// the reduction reads one voxel past every face, because trilinear interpolation inside the cell
// does too: without it the majorant can come out below the extinction and the estimator is biased
const BORDER = 1;
// covers the float32 logarithm in the shader against this float64 one
const HEADROOM = 1.0 + 1e-5;
// alpha 1.0 has infinite extinction; the cap keeps the majorant finite (mean free path 1/500)
const ALPHA_MAX = 0.998;
// the transfer function is read at min(scaled, 0.99), so nothing above it is reachable
const TF_TOP = 0.99;

// extinction per unit of the box's local frame for a transfer function alpha: Volume.js takes
// 1 - (1 - a)^(step * alpha_coef) per step
function alphaToSigma(alphaCoef, alpha) {
    return -alphaCoef * Math.log(1.0 - Math.min(alpha, ALPHA_MAX));
}

// the alpha ramp of a transfer function texture (a canvas gradient or a data texture)
function transferFunctionAlpha(tf) {
    const { image } = tf;
    let data = image && image.data;

    if (!data && image && typeof image.getContext === 'function') {
        data = image.getContext('2d').getImageData(0, 0, image.width, image.height).data;
    }

    if (!data) {
        return new Float32Array([1.0]);
    }

    const alpha = new Float32Array(data.length / 4);

    for (let i = 0; i < alpha.length; i++) {
        alpha[i] = data[i * 4 + 3] / 255.0;
    }

    return alpha;
}

// st[k] holds the maximum over every window of 2^k entries, so a range maximum is two lookups
function buildSparseMax(alpha) {
    const n = alpha.length;
    const levels = Math.max(1, Math.floor(Math.log2(n)) + 1);
    const st = [alpha];

    for (let k = 1; k < levels; k++) {
        const half = 1 << (k - 1);
        const prev = st[k - 1];
        const cur = new Float32Array(n);

        for (let i = 0; i + (1 << k) <= n; i++) {
            cur[i] = Math.max(prev[i], prev[i + half]);
        }

        st.push(cur);
    }

    return st;
}

// maximum over [lo, hi], both inclusive
function rangeMax(st, lo, hi) {
    const k = 31 - Math.clz32(hi - lo + 1);

    return Math.max(st[k][lo], st[k][hi - (1 << k) + 1]);
}

// one invocation per macrocell: the min and max of the raw volume over the cell and its border
class ReduceKernel extends ComputeKernel {
    constructor(volume, out, voxels, cells) {
        const params = {
            globalId,
            volume: texture3D(volume),
            out: storage(out, 'vec2', out.count),
            voxels: uniform(voxels),
            cells: uniform(cells),
        };

        const fn = wgslTagFn/* wgsl */`
            fn compute( globalId: vec3u ) -> void {

                let cells = vec3u( ${params.cells} );
                let index = globalId.x;

                if ( index >= cells.x * cells.y * cells.z ) {

                    return;

                }

                let cell = vec3i(
                    i32( index % cells.x ),
                    i32( ( index / cells.x ) % cells.y ),
                    i32( index / ( cells.x * cells.y ) ),
                );
                let voxels = vec3i( ${params.voxels} );
                let lo = max( cell * ${CELL_SIZE} - ${BORDER}, vec3i( 0 ) );
                let hi = min( ( cell + vec3i( 1 ) ) * ${CELL_SIZE} + ${BORDER}, voxels ) - vec3i( 1 );
                var vmin = 1e30;
                var vmax = -1e30;

                for ( var z = lo.z; z <= hi.z; z ++ ) {

                    for ( var y = lo.y; y <= hi.y; y ++ ) {

                        for ( var x = lo.x; x <= hi.x; x ++ ) {

                            let v = textureLoad( ${params.volume}, vec3i( x, y, z ), 0 ).x;

                            // the raster reads NaN as no matter, and min() with one is undefined
                            if ( v == v ) {

                                vmin = min( vmin, v );
                                vmax = max( vmax, v );

                            }

                        }

                    }

                }

                ${params.out}[ index ] = vec2f( vmin, vmax );

            }
        `;

        super(fn(params));
    }
}

class MajorantGrid {
    constructor(renderer) {
        this.renderer = renderer;
        this.texture = null;
        this.cells = new THREE.Vector3(1, 1, 1);
        // uvw times this is the ray's coordinate in cells; not the cell count, because the
        // last cell reaches past the box when the voxel count is not a multiple of the edge
        this.scale = new THREE.Vector3(1, 1, 1);
        // the reduction is the expensive half and only the volume's own data feeds it
        this.reduced = {
            source: null, version: -1, dims: null, minmax: null,
        };
        this.built = '';
    }

    // the per-cell min and max of the raw volume
    reduce(source) {
        const { image } = source;
        const voxels = [image.width, image.height, image.depth];
        const cached = this.reduced;

        if (cached.minmax !== null && cached.source === source && cached.version === source.version) {
            return Promise.resolve(cached);
        }

        const cells = voxels.map((n) => Math.ceil(n / CELL_SIZE));
        const count = cells[0] * cells[1] * cells[2];
        const out = new THREE.StorageBufferAttribute(count, 2);
        const kernel = new ReduceKernel(
            source,
            out,
            new THREE.Vector3(voxels[0], voxels[1], voxels[2]),
            new THREE.Vector3(cells[0], cells[1], cells[2]),
        );
        const { renderer } = this;

        renderer.compute(kernel.kernel, [Math.ceil(count / 64)]);

        return renderer.getArrayBufferAsync(out).then((buffer) => {
            this.reduced = {
                source, version: source.version, dims: cells, minmax: new Float32Array(buffer),
            };

            return this.reduced;
        });
    }

    /**
     * The grid the shader walks: one cell at the global majorant right away, and the reduced grid
     * once the readback lands. Resolves with the grid when it is in place, or null when the
     * reduction failed and the single cell stays.
     */
    build({
        source, transferFunction, low, high, alphaCoef, sigmaMax,
    }) {
        const key = [source.id, source.version, transferFunction.id, transferFunction.version,
            low, high, alphaCoef].join('|');

        if (key === this.built && this.texture !== null) {
            return Promise.resolve(this.current());
        }

        this.single(sigmaMax);

        return this.reduce(source).then((reduced) => {
            if (key === this.built && this.texture !== null && this.cells.x * this.cells.y * this.cells.z > 1) {
                return this.current();
            }

            const alpha = transferFunctionAlpha(transferFunction);
            const st = buildSparseMax(alpha);
            const { dims } = reduced;
            const count = dims[0] * dims[1] * dims[2];
            const sigma = new Float32Array(count);
            const range = high - low;
            const last = alpha.length - 1;

            for (let i = 0; i < count; i++) {
                const vmin = reduced.minmax[i * 2];
                const vmax = reduced.minmax[i * 2 + 1];

                if (!(vmax >= vmin) || !(range !== 0)) {
                    // every voxel NaN, or a colour range the raster itself cannot map
                    sigma[i] = vmax >= vmin ? sigmaMax : 0.0;
                } else {
                    let s0 = (vmin - low) / range;
                    let s1 = (vmax - low) / range;

                    if (s0 > s1) {
                        const swap = s0;

                        s0 = s1;
                        s1 = swap;
                    }

                    if (!(s1 > 0.0)) {
                        // the whole cell sits at or below low, where the raster draws nothing
                        sigma[i] = 0.0;
                    } else {
                        const lo = Math.min(Math.max(Math.floor(Math.max(s0, 0.0) * alpha.length), 0), last);
                        const hi = Math.min(Math.max(Math.floor(Math.min(s1, TF_TOP) * alpha.length), 0), last);
                        const a = rangeMax(st, Math.min(lo, hi), hi);

                        sigma[i] = a > 0.0 ? alphaToSigma(alphaCoef, a) * HEADROOM : 0.0;
                    }
                }
            }

            this.built = key;

            return this.upload(sigma, dims, [
                source.image.width / CELL_SIZE,
                source.image.height / CELL_SIZE,
                source.image.depth / CELL_SIZE,
            ]);
        }, (e) => {
            console.warn(`K3D.cinematic: the majorant grid could not be reduced, the global bound stays: ${e.message}`);

            return null;
        });
    }

    // the degenerate grid: one cell over the whole box, at the global majorant, which makes
    // the walk the plain Woodcock loop
    single(sigmaMax) {
        this.built = `single|${sigmaMax}`;

        return this.upload(new Float32Array([sigmaMax]), [1, 1, 1], [1, 1, 1]);
    }

    upload(sigma, dims, scale) {
        const fits = this.texture !== null && this.texture.image.width === dims[0]
            && this.texture.image.height === dims[1] && this.texture.image.depth === dims[2];

        if (!fits) {
            if (this.texture !== null) {
                this.texture.dispose();
            }

            this.texture = new THREE.Data3DTexture(sigma, dims[0], dims[1], dims[2]);
            this.texture.format = THREE.RedFormat;
            this.texture.type = THREE.FloatType;
            this.texture.minFilter = THREE.NearestFilter;
            this.texture.magFilter = THREE.NearestFilter;
            this.texture.generateMipmaps = false;
            this.texture.unpackAlignment = 1;
        } else {
            this.texture.image.data = sigma;
        }

        this.texture.needsUpdate = true;
        this.cells.set(dims[0], dims[1], dims[2]);
        this.scale.set(scale[0], scale[1], scale[2]);

        return this.current();
    }

    current() {
        return { texture: this.texture, cells: this.cells, scale: this.scale };
    }

    dispose() {
        if (this.texture !== null) {
            this.texture.dispose();
            this.texture = null;
        }

        this.reduced = {
            source: null, version: -1, dims: null, minmax: null,
        };
        this.built = '';
    }
}

module.exports = {
    MajorantGrid,
    alphaToSigma,
    transferFunctionAlpha,
    CELL_SIZE,
    ALPHA_MAX,
    HEADROOM,
};
