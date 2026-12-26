// Participating media on the WebGPU tracer, through its function hooks rather than a fork
// (migration study §3.7). A scattering event inside a volume box is reported as a hit on the
// volume's owner - a degenerate triangle carrying the box's world matrix: the local position
// rides in barycoord and indices.x is a sentinel, so sampleTrianglePoint returns that position
// and the shading model scatters a gas event with the Henyey-Greenstein phase function. A medium
// event on a shadow ray is occlusion: delta-tracking transmittance.
const THREE = require('three');
const { wgslTagFn, rayStruct, contextProxy } = require('three-mesh-bvh/webgpu');
const { GLTFShadingModel } = require('three-gpu-pathtracer/src/webgpu/shadingModels/GLTFShadingModel.js');
const { scatterRecordStruct, hitRecordStruct } = require('three-gpu-pathtracer/src/webgpu/nodes/structs.wgsl.js');
const { rand2, rand4, RNG_INDEX_SCATTER_DIRECTION } = require('three-gpu-pathtracer/src/webgpu/nodes/random.wgsl.js');
const {
    MajorantGrid, alphaToSigma, transferFunctionAlpha, ALPHA_MAX, HEADROOM,
} = require('./majorantGrid');

const { uniform, texture, texture3D } = THREE.TSL;

// sobol dimensions seeding the tracking loop's own generator, one per ray kind so a shadow ray
// and the bounce from the same vertex do not walk the same sequence
const RNG_INDEX_MEDIUM_DISTANCE = 40;
const RNG_INDEX_MEDIUM_SHADOW = 41;
const MEDIUM_INDEX = 0xFFFFFFFF;
// bounds the tracking loop where the majorant dwarfs the extinction along the ray
const MAX_STEPS = 2048;
// bounds the walk over the majorant grid; a ray crosses at most nx + ny + nz cells
const MAX_CELLS = 2048;
// Henyey-Greenstein asymmetry of the gas events, as the WebGL integrator had it: the default of
// the volume's scattering_anisotropy
const PHASE_G = 0.85;
// Kroes' hybrid: a collision on the camera path is shaded as a surface with probability
// 1 - exp(-SURFACE_K * m), m the intensity change per voxel along the gradient
const SURFACE_K = 8.0;
// indices.y of a medium event: shaded as a surface, or scattered as gas
const SURFACE_EVENT = 1;
const GAS_EVENT = 0;

const pcg = wgslTagFn/* wgsl */`
    fn k3dMediumPcg( state: ptr<function, vec4u> ) -> f32 {

        var v = *state * 1664525u + 1013904223u;
        v.x += v.y * v.w;
        v.y += v.z * v.x;
        v.z += v.x * v.y;
        v.w += v.y * v.z;
        v = v ^ ( v >> vec4u( 16u ) );
        v.x += v.y * v.w;
        v.y += v.z * v.x;
        v.z += v.x * v.y;
        v.w += v.y * v.z;
        *state = v;

        return f32( v.x ) / 4294967295.0;

    }
`;

// The medium hooks into parts of three-gpu-pathtracer that are not its public API. A version
// that moved one of them fails here, naming it, instead of somewhere inside a shader build.
function hook(owner, path) {
    const value = path.split('.').reduce(
        (object, key) => (object === undefined || object === null ? undefined : object[key]),
        owner,
    );

    if (value === undefined || value === null) {
        throw new Error(`K3D: three-gpu-pathtracer has no "${path}" for the volume medium to hook into; `
            + 'the library changed under cinematic/medium.js');
    }

    return value;
}

/**
 * The proxy for a traced volume: one degenerate triangle under the box's matrix. Rays never hit
 * it; it exists to own a transform slot and a material the medium events report.
 */
function createMediumOwner(matrixWorld, albedo) {
    const geometry = new THREE.BufferGeometry();

    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(9), 3));
    geometry.setAttribute('normal', new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), 3));
    // the tracer packs vertex colours only when a geometry has them, and the events carry theirs
    geometry.setAttribute('color', new THREE.BufferAttribute(new Float32Array(12).fill(1), 4));

    // the albedo of an event is the transfer function colour of its point, in the vertex colour
    const material = new THREE.MeshPhysicalMaterial({
        color: albedo, roughness: 1.0, metalness: 0.0, vertexColors: true,
    });

    const mesh = new THREE.Mesh(geometry, material);

    mesh.matrixAutoUpdate = false;
    mesh.matrix.copy(matrixWorld);
    mesh.matrixWorld.copy(matrixWorld);
    mesh.userData.k3dMediumOwner = true;

    return mesh;
}

const hgPhase = wgslTagFn/* wgsl */`
    fn k3dHGPhase( cosTheta: f32, g: f32 ) -> f32 {

        let denom = 1.0 + g * g - 2.0 * g * cosTheta;

        return ( 1.0 - g * g ) / ( 4.0 * PI * denom * sqrt( denom ) );

    }
`;

// the scattered direction about the propagation direction d
const hgSample = wgslTagFn/* wgsl */`
    fn k3dHGSample( d: vec3f, g: f32, u: vec2f ) -> vec3f {

        var cosTheta = 1.0 - 2.0 * u.x;

        if ( abs( g ) > 1e-3 ) {

            let sq = ( 1.0 - g * g ) / ( 1.0 - g + 2.0 * g * u.x );
            cosTheta = ( 1.0 + g * g - sq * sq ) / ( 2.0 * g );

        }

        let sinTheta = sqrt( max( 0.0, 1.0 - cosTheta * cosTheta ) );
        let phi = 2.0 * PI * u.y;
        let s = select( -1.0, 1.0, d.z >= 0.0 );
        let a = -1.0 / ( s + d.z );
        let b = d.x * d.y * a;
        let t1 = vec3f( 1.0 + s * d.x * d.x * a, s * b, -s * d.x );
        let t2 = vec3f( b, s + d.y * d.y * a, -d.y );

        return normalize( t1 * sinTheta * cos( phi ) + t2 * sinTheta * sin( phi ) + d * cosTheta );

    }
`;

/**
 * The tracer's glTF shading with the medium's events in front of it: a surface event is a rough
 * dielectric along the density gradient, a gas event scatters by the phase function.
 */
class MediumShadingModel extends GLTFShadingModel {
    constructor(params) {
        super();
        this.k3dParams = params;
    }

    updateFunctions() {
        super.updateFunctions();

        const { structs, fns } = this;
        const { g, roughness, metalness } = this.k3dParams;
        // the raw nodes: through the proxy they would resolve to the wrappers assigned below
        const getSurfaceRecord = hook(fns, 'getSurfaceRecord.proxyObject.getSurfaceRecord');
        const bsdfSample = hook(fns, 'bsdfSample.proxyObject.bsdfSample');
        const bsdfEvalPdf = hook(fns, 'bsdfEvalPdf.proxyObject.bsdfEvalPdf');
        const attributesStruct = contextProxy('bvhData.structs.attributes');

        this.k3dRawSurfaceRecord = getSurfaceRecord;

        fns.getSurfaceRecord = wgslTagFn/* wgsl */`
            fn k3dMediumSurfaceRecord(
                material: ${structs.material},
                objectColor: vec4f,
                vertexData: ${attributesStruct},
                hit: ${hitRecordStruct},
                view: vec3f,
                blurRoughness: f32,
            ) -> ${structs.surfaceRecord} {

                if ( hit.indices.x != ${MEDIUM_INDEX}u || hit.indices.y != ${SURFACE_EVENT}u ) {

                    return ${getSurfaceRecord}( material, objectColor, vertexData, hit, view, blurRoughness );

                }

                // a surface event: a rough dielectric along the density gradient, as the WebGL
                // integrator shaded it
                var surfaceMaterial = material;
                surfaceMaterial.roughness = ${roughness};
                surfaceMaterial.metalness = ${metalness};
                surfaceMaterial.ior = 1.5;
                surfaceMaterial.transmission = 0.0;

                var surfaceData = vertexData;
                surfaceData.normal = vec4f( hit.normal, 0.0 );

                return ${getSurfaceRecord}( surfaceMaterial, objectColor, surfaceData, hit, view, blurRoughness );

            }
        `;

        fns.bsdfSample = wgslTagFn/* wgsl */`
            fn k3dBsdfSample( hit: ${hitRecordStruct}, surf: ${structs.surfaceRecord}, worldWo: vec3f )
                -> ${scatterRecordStruct} {

                if ( hit.indices.x == ${MEDIUM_INDEX}u && hit.indices.y == ${GAS_EVENT}u ) {

                    var record: ${scatterRecordStruct};
                    let wi = ${hgSample}( - worldWo, ${g}, ${rand2}( ${RNG_INDEX_SCATTER_DIRECTION} ) );
                    let phase = ${hgPhase}( dot( - worldWo, wi ), ${g} );

                    record.direction = wi;
                    record.pdf = phase;
                    record.color = surf.color * phase;
                    record.isTransmissive = false;

                    return record;

                }

                return ${bsdfSample}( hit, surf, worldWo );

            }
        `;

        fns.bsdfEvalPdf = wgslTagFn/* wgsl */`
            fn k3dBsdfEvalPdf( hit: ${hitRecordStruct}, surf: ${structs.surfaceRecord}, worldWo: vec3f, worldWi: vec3f )
                -> ${scatterRecordStruct} {

                if ( hit.indices.x == ${MEDIUM_INDEX}u && hit.indices.y == ${GAS_EVENT}u ) {

                    var record: ${scatterRecordStruct};
                    let phase = ${hgPhase}( dot( - worldWo, worldWi ), ${g} );

                    record.direction = worldWi;
                    record.pdf = phase;
                    record.color = surf.color * phase;
                    record.isTransmissive = false;

                    return record;

                }

                return ${bsdfEvalPdf}( hit, surf, worldWo, worldWi );

            }
        `;
    }
}

/**
 * @param {WebGPUPathTracer} tracer
 */
module.exports = function createMedium(tracer) {
    const placeholder3D = new THREE.Data3DTexture(new Float32Array(1), 1, 1, 1);

    placeholder3D.format = THREE.RedFormat;
    placeholder3D.type = THREE.FloatType;
    placeholder3D.needsUpdate = true;

    const placeholderTF = new THREE.DataTexture(new Uint8Array(4), 1, 1);

    placeholderTF.needsUpdate = true;

    const params = {
        active: uniform(0, 'uint'),
        ownerSlot: uniform(0, 'uint'),
        worldToLocal: uniform(new THREE.Matrix4()),
        // read with textureLoad only: a sampler would tie the kernels' bind layout to whether the
        // texture at compile time was filterable, and a nearest-filtered volume (interpolation
        // off, or the placeholder) would leave every kernel with an invalid pipeline
        volume: texture3D(placeholder3D),
        interpolate: uniform(1, 'uint'),
        transferFunction: texture(placeholderTF),
        low: uniform(0.0),
        high: uniform(1.0),
        alphaCoef: uniform(1.0),
        // the local majorant per macrocell, one cell at the global bound until the reduction lands
        majorantGrid: texture3D(placeholder3D),
        majorantCells: uniform(new THREE.Vector3(1, 1, 1)),
        majorantScale: uniform(new THREE.Vector3(1, 1, 1)),
        lightScale: uniform(1.0),
        g: uniform(PHASE_G),
        roughness: uniform(0.25),
        metalness: uniform(0.0),
        gradientStep: uniform(new THREE.Vector3(0.005, 0.005, 0.005)),
        gradientScale: uniform(1.0),
        surfaceK: uniform(SURFACE_K),
        // a camera ray starts at the eye, within the aperture: the hook has no bounce index
        cameraPosition: uniform(new THREE.Vector3()),
        cameraTolerance: uniform(0.0),
    };

    // the raw volume value at a texture coordinate: trilinear by hand, as a linear filter has it
    // (texel centres at (i + 0.5) / n, clamped to the edge), or the nearest voxel
    const fetchVolume = wgslTagFn/* wgsl */`
        fn k3dMediumFetch( uvw: vec3f ) -> f32 {

            let size = vec3i( textureDimensions( ${params.volume} ) );
            let top = size - vec3i( 1 );

            if ( ${params.interpolate} == 0u ) {

                let voxel = clamp( vec3i( floor( uvw * vec3f( size ) ) ), vec3i( 0 ), top );

                return textureLoad( ${params.volume}, voxel, 0 ).x;

            }

            let p = uvw * vec3f( size ) - vec3f( 0.5 );
            let base = vec3i( floor( p ) );
            let f = p - floor( p );
            let a = clamp( base, vec3i( 0 ), top );
            let b = clamp( base + vec3i( 1 ), vec3i( 0 ), top );

            let c000 = textureLoad( ${params.volume}, vec3i( a.x, a.y, a.z ), 0 ).x;
            let c100 = textureLoad( ${params.volume}, vec3i( b.x, a.y, a.z ), 0 ).x;
            let c010 = textureLoad( ${params.volume}, vec3i( a.x, b.y, a.z ), 0 ).x;
            let c110 = textureLoad( ${params.volume}, vec3i( b.x, b.y, a.z ), 0 ).x;
            let c001 = textureLoad( ${params.volume}, vec3i( a.x, a.y, b.z ), 0 ).x;
            let c101 = textureLoad( ${params.volume}, vec3i( b.x, a.y, b.z ), 0 ).x;
            let c011 = textureLoad( ${params.volume}, vec3i( a.x, b.y, b.z ), 0 ).x;
            let c111 = textureLoad( ${params.volume}, vec3i( b.x, b.y, b.z ), 0 ).x;

            let x00 = mix( c000, c100, f.x );
            let x10 = mix( c010, c110, f.x );
            let x01 = mix( c001, c101, f.x );
            let x11 = mix( c011, c111, f.x );

            return mix( mix( x00, x10, f.y ), mix( x01, x11, f.y ), f.z );

        }
    `;

    // the medium at a box-local point (+0.5, the raster's texture coordinate): the transfer
    // function colour in .rgb and the extinction per local unit in .w
    const sampleMedium = wgslTagFn/* wgsl */`
        fn k3dMediumSample( uvw: vec3f ) -> vec4f {

            let px = ${fetchVolume}( uvw );
            let range = ${params.high} - ${params.low};
            let scaled = select( 0.5, ( px - ${params.low} ) / range, range != 0.0 );

            // the raster skips samples at or below low; the negated test also drops NaN
            if ( ! ( scaled > 0.0 ) ) {

                return vec4f( 0.0 );

            }

            let size = i32( textureDimensions( ${params.transferFunction} ).x );
            let i = clamp( i32( min( scaled, 0.99 ) * f32( size ) ), 0, size - 1 );
            let tf = textureLoad( ${params.transferFunction}, vec2i( i, 0 ), 0 );
            let sigma = - ${params.alphaCoef} * log( 1.0 - min( tf.a, ${ALPHA_MAX} ) );

            return vec4f( tf.rgb, sigma );

        }
    `;

    // the raster's normalised intensity at a texture coordinate, 0 at or below low
    const scaledAt = wgslTagFn/* wgsl */`
        fn k3dMediumScaled( uvw: vec3f ) -> f32 {

            let px = ${fetchVolume}( uvw );
            let range = ${params.high} - ${params.low};
            let scaled = select( 0.5, ( px - ${params.low} ) / range, range != 0.0 );

            return select( 0.0, min( scaled, 1.0 ), scaled > 0.0 );

        }
    `;

    // the surface normal of a collision Kroes' hybrid shades as a surface, or zero for gas: the
    // gradient points to falling density along the box axes, which in world space are the
    // normalised columns of the inverse transpose
    const classify = wgslTagFn/* wgsl */`
        fn k3dMediumClassify( uvw: vec3f, direction: vec3f, u: f32 ) -> vec3f {

            let h = ${params.gradientStep};
            let g = vec3f(
                ${scaledAt}( uvw - vec3f( h.x, 0.0, 0.0 ) ) - ${scaledAt}( uvw + vec3f( h.x, 0.0, 0.0 ) ),
                ${scaledAt}( uvw - vec3f( 0.0, h.y, 0.0 ) ) - ${scaledAt}( uvw + vec3f( 0.0, h.y, 0.0 ) ),
                ${scaledAt}( uvw - vec3f( 0.0, 0.0, h.z ) ) - ${scaledAt}( uvw + vec3f( 0.0, 0.0, h.z ) )
            );
            let m = length( g ) * ${params.gradientScale};

            if ( ! ( ${params.surfaceK} > 0.0 ) || u >= 1.0 - exp( - ${params.surfaceK} * m ) ) {

                return vec3f( 0.0 );

            }

            let w = ${params.worldToLocal};
            let axes = transpose( mat3x3f( w[ 0 ].xyz, w[ 1 ].xyz, w[ 2 ].xyz ) );
            let n = normalize( axes[ 0 ] ) * g.x + normalize( axes[ 1 ] ) * g.y + normalize( axes[ 2 ] ) * g.z;

            if ( ! ( dot( n, n ) > 1e-20 ) ) {

                return vec3f( 0.0 );

            }

            let nn = normalize( n );

            return select( nn, - nn, dot( nn, direction ) > 0.0 );

        }
    `;

    const previousModel = tracer.getShadingModel();
    const shadingModel = new MediumShadingModel(params);

    tracer.setShadingModel(shadingModel);
    previousModel.dispose();

    const grid = new MajorantGrid(hook(tracer, '_renderer'));
    // the reduction in flight for the current volume, or null
    let pending = null;
    let gridGeneration = 0;

    // Every setScene builds new BVH data with a new texture-atlas info array, and its uniform is
    // named after the node's id - the one difference between the kernels of two scenes. Named
    // once, the WGSL of a scene is the WGSL of the last, and three and Dawn reuse the compiled
    // pipelines: a JIT of the material kernel is ~25 s on the LLVM SwiftShader of the test image.
    function nameAtlasInfo(roots) {
        const found = new Set();
        const visited = new Set();

        // the tracer's functions embed their dependencies as template args (WGSLTagFnNode.args)
        // or as includes (three's FunctionNode), neither of which Node.traverse visits
        const visit = (value) => {
            // a callable wrapper (wgslFn, wgslTagFn) carries its node as functionNode
            if (!value || (typeof value !== 'object' && typeof value !== 'function') || visited.has(value)) {
                return;
            }

            visited.add(value);

            if (Array.isArray(value)) {
                value.forEach(visit);

                return;
            }

            if (value.isBufferNode && value.elementType === 'uvec4' && value.name === '') {
                found.add(value);
            }

            visit(value.functionNode);
            visit(value.node);
            visit(value.includes);
            visit(value.args);
        };

        roots.forEach(visit);

        if (found.size === 1) {
            found.values().next().value.name = 'k3dAtlasInfo';
        }
    }

    // the box-local segment [t, tEnd] a world ray crosses, and the ray in box-local coordinates;
    // d is left unnormalised so that t is the same parameter as in world space
    const clipToBox = wgslTagFn/* wgsl */`
        fn k3dMediumClip( ray: ${rayStruct}, o: ptr<function, vec3f>, d: ptr<function, vec3f> ) -> vec2f {

            *o = ( ${params.worldToLocal} * vec4f( ray.origin, 1.0 ) ).xyz;
            *d = ( ${params.worldToLocal} * vec4f( ray.direction, 0.0 ) ).xyz;
            let inv = 1.0 / *d;
            let ta = ( vec3f( -0.5 ) - *o ) * inv;
            let tb = ( vec3f( 0.5 ) - *o ) * inv;
            let tmin = min( ta, tb );
            let tmax = max( ta, tb );
            var tEnd = min( min( tmax.x, tmax.y ), tmax.z );

            if ( ray.maxDist > 0.0 ) {

                tEnd = min( tEnd, ray.maxDist );

            }

            return vec2f( max( max( max( tmin.x, tmin.y ), tmin.z ), 0.0 ), tEnd );

        }
    `;

    // Woodcock tracking at the majorant of the cell in front of the ray rather than of the whole
    // box, walking the grid with a 3D-DDA: an empty cell is crossed in one step, and restarting the
    // exponential at every boundary is exact because it is memoryless. The t of the collision, or
    // -1; a ray that exhausts the step cap is scattered where it stands
    const track = wgslTagFn/* wgsl */`
        fn k3dMediumTrack( o: vec3f, d: vec3f, tStart: f32, tEnd: f32, state: ptr<function, vec4u> ) -> f32 {

            // extinction and majorant are per local unit; dirLen converts them to per unit of t
            let dirLen = length( d );
            var t = tStart;

            // the ray in cell coordinates: one unit is one macrocell and the grid spans the box
            let gO = ( o + vec3f( 0.5 ) ) * ${params.majorantScale};
            let gD = d * ${params.majorantScale};
            let nCells = vec3i( ${params.majorantCells} );
            var cell = clamp( vec3i( floor( gO + gD * t ) ), vec3i( 0 ), nCells - vec3i( 1 ) );
            var stepDir = vec3i( 0 );
            // per axis: the t of the next cell boundary, and the t it takes to cross one whole cell
            var tNext = vec3f( 1e30 );
            var tDelta = vec3f( 1e30 );

            if ( abs( gD.x ) > 1e-12 ) {

                stepDir.x = select( -1, 1, gD.x > 0.0 );
                tDelta.x = abs( 1.0 / gD.x );
                tNext.x = max( ( f32( cell.x ) + max( f32( stepDir.x ), 0.0 ) - gO.x ) / gD.x, t );

            }

            if ( abs( gD.y ) > 1e-12 ) {

                stepDir.y = select( -1, 1, gD.y > 0.0 );
                tDelta.y = abs( 1.0 / gD.y );
                tNext.y = max( ( f32( cell.y ) + max( f32( stepDir.y ), 0.0 ) - gO.y ) / gD.y, t );

            }

            if ( abs( gD.z ) > 1e-12 ) {

                stepDir.z = select( -1, 1, gD.z > 0.0 );
                tDelta.z = abs( 1.0 / gD.z );
                tNext.z = max( ( f32( cell.z ) + max( f32( stepDir.z ), 0.0 ) - gO.z ) / gD.z, t );

            }

            var steps = 0u;

            for ( var c = 0u; c < ${MAX_CELLS}u; c ++ ) {

                let tCell = min( min( tNext.x, tNext.y ), tNext.z );
                let tSeg = min( tCell, tEnd );
                // the comparison below is false for NaN, so a NaN majorant reads as no medium
                let sigmaMax = textureLoad( ${params.majorantGrid}, cell, 0 ).x * dirLen;

                if ( sigmaMax > 0.0 ) {

                    loop {

                        if ( steps >= ${MAX_STEPS}u ) {

                            return t;

                        }

                        steps ++;
                        t -= log( max( ${pcg}( state ), 1e-8 ) ) / sigmaMax;

                        if ( t >= tSeg ) {

                            break;

                        }

                        let sigma = ${sampleMedium}( o + d * t + vec3f( 0.5 ) ).w * dirLen;

                        if ( ${pcg}( state ) * sigmaMax < sigma ) {

                            return t;

                        }

                    }

                }

                if ( tSeg >= tEnd ) {

                    return -1.0;

                }

                t = tCell;

                if ( tCell == tNext.x ) {

                    cell.x += stepDir.x;
                    tNext.x += tDelta.x;

                } else if ( tCell == tNext.y ) {

                    cell.y += stepDir.y;
                    tNext.y += tDelta.y;

                } else {

                    cell.z += stepDir.z;
                    tNext.z += tDelta.z;

                }

                if ( any( cell < vec3i( 0 ) ) || any( cell >= nCells ) ) {

                    return -1.0;

                }

            }

            return -1.0;

        }
    `;

    function wrap(bvhData) {
        // the raw nodes, before the setters below replace them: through the proxy they would
        // resolve to the wrappers themselves
        const raw = hook(bvhData, 'fns.raycastFirstHit.proxyObject');
        const raycast = hook(raw, 'raycastFirstHit');
        const raycastShadow = hook(raw, 'raycastShadow');
        const sampleTrianglePoint = hook(raw, 'sampleTrianglePoint');
        const resultStruct = raycast.outputType;
        const attributesStruct = bvhData.structs.attributes;

        nameAtlasInfo([shadingModel.k3dRawSurfaceRecord, raycast, raycastShadow]);

        const mediumRaycast = wgslTagFn/* wgsl */`
            fn k3dMediumRaycast( ray: ${rayStruct}, result: ptr<function, ${resultStruct}> ) -> bool {

                let hit = ${raycast}( ray, result );

                if ( ${params.active} == 0u ) {

                    return hit;

                }

                var o: vec3f;
                var d: vec3f;
                let span = ${clipToBox}( ray, &o, &d );
                var tEnd = span.y;

                if ( hit ) {

                    // a collision at the far end would land on the surface the ray already hit
                    tEnd = min( tEnd, ( *result ).dist * ( 1.0 - 1e-5 ) );

                }

                if ( tEnd <= span.x ) {

                    return hit;

                }

                var state = bitcast<vec4u>( ${rand4}( ${RNG_INDEX_MEDIUM_DISTANCE}u ) );
                let t = ${track}( o, d, span.x, tEnd, &state );

                if ( t < 0.0 ) {

                    return hit;

                }

                // the line of a camera ray passes through the eye, within the aperture: only those
                // collisions may be shaded as a surface (Kroes' hybrid)
                let cameraRay = length( cross( ${params.cameraPosition} - ray.origin, ray.direction ) )
                    <= ${params.cameraTolerance};
                var kind = ${GAS_EVENT}u;
                var normal = - ray.direction;

                if ( cameraRay ) {

                    let n = ${classify}( o + d * t + vec3f( 0.5 ), ray.direction, ${pcg}( &state ) );

                    if ( dot( n, n ) > 0.0 ) {

                        kind = ${SURFACE_EVENT}u;
                        normal = n;

                    }

                }

                ( *result ).didHit = true;
                ( *result ).dist = t;
                ( *result ).objectIndex = ${params.ownerSlot};
                ( *result ).barycoord = o + d * t;
                ( *result ).indices = vec4u( ${MEDIUM_INDEX}u, kind, ${MEDIUM_INDEX}u, ${MEDIUM_INDEX}u );
                ( *result ).normal = normal;
                ( *result ).side = 1.0;

                return true;

            }
        `;

        mediumRaycast.outputType = resultStruct;

        // transmittance by delta tracking: a collision anywhere before the light is occlusion
        const mediumRaycastShadow = wgslTagFn/* wgsl */`
            fn k3dMediumRaycastShadow( ray: ${rayStruct}, result: ptr<function, ${resultStruct}> ) -> bool {

                if ( ${raycastShadow}( ray, result ) ) {

                    return true;

                }

                if ( ${params.active} == 0u ) {

                    return false;

                }

                var o: vec3f;
                var d: vec3f;
                let span = ${clipToBox}( ray, &o, &d );

                if ( span.y <= span.x ) {

                    return false;

                }

                var state = bitcast<vec4u>( ${rand4}( ${RNG_INDEX_MEDIUM_SHADOW}u ) );

                if ( ${track}( o, d, span.x, span.y, &state ) < 0.0 ) {

                    return false;

                }

                ( *result ).didHit = true;

                return true;

            }
        `;

        mediumRaycastShadow.outputType = resultStruct;

        const mediumSampleTrianglePoint = wgslTagFn/* wgsl */`
            fn k3dMediumSampleTrianglePoint( barycoord: vec3f, indices: vec3u, attributesOffset: u32 )
                -> ${attributesStruct} {

                if ( indices.x == ${MEDIUM_INDEX}u ) {

                    var result: ${attributesStruct};
                    result.position = barycoord;
                    result.normal = vec4f( 0.0, 0.0, 1.0, 0.0 );
                    let medium = ${sampleMedium}( barycoord + vec3f( 0.5 ) );
                    // light_scale exposes the medium by its albedo: a simplification of the WebGL
                    // integrator, which scaled only the light collected at its events (decision D12)
                    result.color = vec4f( medium.rgb * ${params.lightScale}, 1.0 );

                    return result;

                }

                return ${sampleTrianglePoint}( barycoord, indices, attributesOffset );

            }
        `;

        bvhData.fns.raycastFirstHit = mediumRaycast;
        bvhData.fns.raycastShadow = mediumRaycastShadow;
        bvhData.fns.sampleTrianglePoint = mediumSampleTrianglePoint;
    }

    // what a scene and an edit of the volume's material hand over alike
    function applyVolume(volume) {
        pending = null;
        params.volume.value = volume.texture;
        params.interpolate.value = volume.texture.minFilter === THREE.NearestFilter ? 0 : 1;
        params.transferFunction.value = volume.transferFunction;
        params.low.value = volume.low;
        params.high.value = volume.high;
        params.alphaCoef.value = volume.alphaCoef;
        params.lightScale.value = Math.max(volume.lightScale, 0.0);
        params.g.value = volume.anisotropy === undefined ? PHASE_G : volume.anisotropy;
        params.roughness.value = volume.roughness;
        params.metalness.value = volume.metalness;

        // one gradient step is gradient_step of the mean box edge in world units, so the
        // differences span the same distance on every axis whatever the voxel shape;
        // over 2 steps, scaled to one mean voxel, they become a rate per voxel
        const size = new THREE.Vector3().setFromMatrixScale(volume.matrixWorld);
        const stepWorld = (volume.gradientStep * (size.x + size.y + size.z)) / 3.0;
        const image = volume.texture.image || {};
        const voxel = new THREE.Vector3(
            size.x / Math.max(image.width || 1, 1),
            size.y / Math.max(image.height || 1, 1),
            size.z / Math.max(image.depth || 1, 1),
        );

        params.gradientStep.value.set(stepWorld / size.x, stepWorld / size.y, stepWorld / size.z);
        params.gradientScale.value = (voxel.x + voxel.y + voxel.z) / (6.0 * stepWorld);
        params.active.value = 1;

        const alpha = transferFunctionAlpha(volume.transferFunction);
        const alphaMax = alpha.reduce((m, v) => Math.max(m, v), 0);
        const sigmaMax = alphaToSigma(volume.alphaCoef, alphaMax) * HEADROOM;
        const generation = ++gridGeneration;
        const applyGrid = (g) => {
            params.majorantGrid.value = g.texture;
            params.majorantCells.value.copy(g.cells);
            params.majorantScale.value.copy(g.scale);
        };

        // the global bound right away; the reduced grid when its readback lands, unless
        // another scene took the tracer meanwhile
        pending = grid.build({
            source: volume.texture,
            transferFunction: volume.transferFunction,
            low: volume.low,
            high: volume.high,
            alphaCoef: volume.alphaCoef,
            sigmaMax,
        }).then((g) => {
            if (g !== null && generation === gridGeneration) {
                applyGrid(g);
            }
        });
        applyGrid(grid.current());
    }

    return {
        /**
         * After every setScene resolves: the BVH data is new, with the tracer's own functions.
         * @param {Object} volume the owner's k3dVolume, or null when the scene has no traced volume
         */
        install(volume, owner) {
            const bvhData = hook(tracer, '_bvhData');

            params.active.value = 0;

            if (volume && owner) {
                const info = bvhData.getObjectInfo(owner);
                const slot = info ? info.objectIndex : -1;

                pending = null;

                if (slot >= 0) {
                    params.ownerSlot.value = slot;
                    params.worldToLocal.value.copy(volume.matrixWorld).invert();
                    applyVolume(volume);
                }
            }

            this.updateCamera(tracer.camera);
            wrap(bvhData);
            // the kernels bake the scene's functions in: flag them to rebuild with the hooks
            hook(tracer, '_pathTracer.setBVHData');
            tracer._pathTracer.setBVHData(bvhData);

            return pending;
        },

        /**
         * The volume's own parameters after an edit that keeps the scene.
         * @return {Promise|null} settles when its majorant grid is in force; null without a volume
         */
        update(volume) {
            if (!volume || params.active.value === 0) {
                return null;
            }

            applyVolume(volume);

            return pending;
        },

        // camera rays are recognised by where they start: the eye, within the aperture
        updateCamera(camera) {
            if (!camera) {
                return;
            }

            camera.updateMatrixWorld();
            params.cameraPosition.value.setFromMatrixPosition(camera.matrixWorld);

            const scale = Math.max(params.cameraPosition.value.length(), 1.0);
            // bokehSize is the aperture diameter in millimetres against metres (PhysicalCamera)
            const aperture = camera.bokehSize > 0 ? camera.bokehSize * 0.5e-3 : 0.0;
            // how far a camera ray's line passes from the eye: the aperture, and float rounding
            params.cameraTolerance.value = aperture * 1.01 + scale * 1e-5;
        },

        params,

        dispose() {
            grid.dispose();
        },
    };
};

module.exports.createMediumOwner = createMediumOwner;
