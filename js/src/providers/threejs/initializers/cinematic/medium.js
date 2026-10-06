// Participating media on the WebGPU tracer, through its function hooks rather than a fork
// (migration study §3.7). A scattering event inside a volume box is reported as a hit on the
// volume's owner - a degenerate triangle carrying the box's world matrix and a medium material:
// the local position rides in barycoord and indices are a sentinel, so sampleTrianglePoint
// returns that position, getSurfaceRecord flags the surface as a volume particle and the material
// scatters it with the Henyey-Greenstein phase function. Shadow rays go through the same raycast,
// so a medium event on one is occlusion: delta-tracking transmittance.
const THREE = require('three');
const { wgslTagFn, rayStruct, rayIntersectionResultStruct } = require('three-mesh-bvh/webgpu');
const { GltfCompliantMaterial } = require('three-gpu-pathtracer/src/webgpu/materials/GltfCompliantMaterial.js');
const { surfaceRecordStruct, scatterRecordStruct, materialStruct } = require('three-gpu-pathtracer/src/webgpu/nodes/structs.wgsl.js');
const { rand2, rand4, RNG_INDEX_SCATTER_DIRECTION } = require('three-gpu-pathtracer/src/webgpu/nodes/random.wgsl.js');

const { uniform, texture, texture3D } = THREE.TSL;

// a material field the medium sets and no surface does: anisotropy is 0, so its rotation is unused
const MEDIUM_SENTINEL = -12345.0;
// sobol dimensions seeding the tracking loop's own generator, one per ray kind so a shadow ray
// and the bounce from the same vertex do not walk the same sequence
const RNG_INDEX_MEDIUM_DISTANCE = 40;
const RNG_INDEX_MEDIUM_SHADOW = 41;
const MEDIUM_INDEX = 0xFFFFFFFF;
// alpha 1.0 has infinite extinction; the cap keeps the majorant finite (mean free path 1/500)
const ALPHA_MAX = 0.998;
// bounds the tracking loop where the majorant dwarfs the extinction along the ray
const MAX_STEPS = 2048;
// covers the float32 logarithm in the shader against the float64 one of the majorant
const HEADROOM = 1.0 + 1e-5;
// Henyey-Greenstein asymmetry of the gas events, as the WebGL integrator had it
const PHASE_G = 0.85;
// Kroes' hybrid: a collision on the camera path is shaded as a surface with probability
// 1 - exp(-SURFACE_K * m), m the intensity change per voxel along the gradient
const SURFACE_K = 8.0;
// indices.y of a medium event: shaded as a surface, or scattered as gas
const SURFACE_EVENT = 1;
const GAS_EVENT = 0;

// extinction per unit of the box's local frame for a transfer function alpha: Volume.js takes
// 1 - (1 - a)^(step * alpha_coef) per step
function alphaToSigma(alphaCoef, alpha) {
    return -alphaCoef * Math.log(1.0 - Math.min(alpha, ALPHA_MAX));
}

// the largest transfer function alpha: a majorant for the whole box
function transferFunctionMaxAlpha(tf) {
    const { image } = tf;
    let data = image && image.data;

    if (!data && image && typeof image.getContext === 'function') {
        data = image.getContext('2d').getImageData(0, 0, image.width, image.height).data;
    }

    if (!data) {
        return 1.0;
    }

    let max = 0;

    for (let i = 3; i < data.length; i += 4) {
        max = Math.max(max, data[i]);
    }

    return max / 255.0;
}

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

/**
 * The proxy for a traced volume: one degenerate triangle under the box's matrix. Rays never hit
 * it; it exists to own a transform slot and a material the medium events report.
 */
function createMediumOwner(matrixWorld, albedo) {
    const geometry = new THREE.BufferGeometry();

    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(9), 3));
    geometry.setAttribute('normal', new THREE.BufferAttribute(new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1]), 3));

    // the albedo of an event is the transfer function colour of its point, in the vertex colour
    const material = new THREE.MeshPhysicalMaterial({
        color: albedo, roughness: 1.0, metalness: 0.0, vertexColors: true,
    });

    material.anisotropyRotation = MEDIUM_SENTINEL;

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
 * The tracer's own material with the phase function in front of it for volume particles.
 */
class MediumMaterial extends GltfCompliantMaterial {
    constructor(params) {
        super();
        this.k3dParams = params;
    }

    getData() {
        const data = super.getData();
        const { g } = this.k3dParams;

        return {
            bsdfSample: wgslTagFn/* wgsl */`
                fn k3dBsdfSample( worldWo: vec3f, surf: ${surfaceRecordStruct} ) -> ${scatterRecordStruct} {

                    if ( surf.volumeParticle ) {

                        var record: ${scatterRecordStruct};
                        let wi = ${hgSample}( - worldWo, ${g}, ${rand2}( ${RNG_INDEX_SCATTER_DIRECTION} ) );
                        let phase = ${hgPhase}( dot( - worldWo, wi ), ${g} );

                        record.direction = wi;
                        record.pdf = phase;
                        record.color = surf.color * phase;
                        record.isTransmissive = false;

                        return record;

                    }

                    return ${data.bsdfSample}( worldWo, surf );

                }
            `,
            bsdfEvalPdf: wgslTagFn/* wgsl */`
                fn k3dBsdfEvalPdf( worldWo: vec3f, worldWi: vec3f, surf: ${surfaceRecordStruct} ) -> ${scatterRecordStruct} {

                    if ( surf.volumeParticle ) {

                        var record: ${scatterRecordStruct};
                        let phase = ${hgPhase}( dot( - worldWo, worldWi ), ${g} );

                        record.direction = worldWi;
                        record.pdf = phase;
                        record.color = surf.color * phase;
                        record.isTransmissive = false;

                        return record;

                    }

                    return ${data.bsdfEvalPdf}( worldWo, worldWi, surf );

                }
            `,
        };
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
        majorant: uniform(0.0),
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

                return textureLoad( ${params.volume}, clamp( vec3i( floor( uvw * vec3f( size ) ) ), vec3i( 0 ), top ), 0 ).x;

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

    tracer.setMaterial(new MediumMaterial(params));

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

    function wrap(bvhData) {
        // the raw nodes, before the setters below replace them: through the proxy they would
        // resolve to the wrappers themselves
        const raw = bvhData.fns.raycastFirstHit.proxyObject;
        const raycast = raw.raycastFirstHit;
        const sampleTrianglePoint = raw.sampleTrianglePoint;
        const getSurfaceRecord = raw.getSurfaceRecord;
        const attributesStruct = bvhData.structs.attributes;

        nameAtlasInfo([getSurfaceRecord, raycast]);

        const mediumRaycast = wgslTagFn/* wgsl */`
            fn k3dMediumRaycast( ray: ${rayStruct}, result: ptr<function, ${rayIntersectionResultStruct}> ) -> bool {

                let hit = ${raycast}( ray, result );

                if ( ${params.active} == 0u ) {

                    return hit;

                }

                // the unit box Volume.js marches, centred on the origin of its matrix; d is left
                // unnormalised so that t is the same parameter as in world space
                let o = ( ${params.worldToLocal} * vec4f( ray.origin, 1.0 ) ).xyz;
                let d = ( ${params.worldToLocal} * vec4f( ray.direction, 0.0 ) ).xyz;
                let inv = 1.0 / d;
                let ta = ( vec3f( -0.5 ) - o ) * inv;
                let tb = ( vec3f( 0.5 ) - o ) * inv;
                let tmin = min( ta, tb );
                let tmax = max( ta, tb );
                var t = max( max( max( tmin.x, tmin.y ), tmin.z ), 0.0 );
                var tEnd = min( min( tmax.x, tmax.y ), tmax.z );

                if ( hit ) {

                    // a collision at the far end would land on the surface the ray already hit
                    tEnd = min( tEnd, ( *result ).dist * ( 1.0 - 1e-5 ) );

                }

                if ( ray.maxDist > 0.0 ) {

                    tEnd = min( tEnd, ray.maxDist );

                }

                // extinction and majorant are per local unit; dirLen converts them to per unit of t
                let dirLen = length( d );
                let sigmaMax = ${params.majorant} * dirLen;

                // negated so a NaN majorant reads as no medium
                if ( tEnd <= t || ! ( sigmaMax > 0.0 ) ) {

                    return hit;

                }

                // Woodcock tracking at the majorant, with a generator of its own for a loop of any
                // length; a ray that exhausts the step cap is absorbed where it stands
                // the line of a camera ray passes through the eye, within the aperture; a camera ray
                // is bounded too (near to far), so maxDist alone does not tell it from a shadow ray
                let cameraRay = length( cross( ${params.cameraPosition} - ray.origin, ray.direction ) )
                    <= ${params.cameraTolerance};
                let shadowRay = ray.maxDist > 0.0 && ! cameraRay;
                let index = select( ${RNG_INDEX_MEDIUM_DISTANCE}u, ${RNG_INDEX_MEDIUM_SHADOW}u, shadowRay );
                var state = bitcast<vec4u>( ${rand4}( index ) );

                for ( var step = 0u; step < ${MAX_STEPS}u; step ++ ) {

                    t -= log( max( ${pcg}( &state ), 1e-8 ) ) / sigmaMax;

                    if ( t >= tEnd ) {

                        return hit;

                    }

                    let sigma = ${sampleMedium}( o + d * t + vec3f( 0.5 ) ).w * dirLen;

                    if ( ${pcg}( &state ) * sigmaMax < sigma ) {

                        break;

                    }

                }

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

        mediumRaycast.outputType = rayIntersectionResultStruct;

        const mediumSampleTrianglePoint = wgslTagFn/* wgsl */`
            fn k3dMediumSampleTrianglePoint( barycoord: vec3f, indices: vec3u ) -> ${attributesStruct} {

                if ( indices.x == ${MEDIUM_INDEX}u ) {

                    var result: ${attributesStruct};
                    result.position = vec4f( barycoord, 1.0 );
                    result.normal = vec4f( 0.0, 0.0, 1.0, 0.0 );
                    let medium = ${sampleMedium}( barycoord + vec3f( 0.5 ) );
                    // light_scale exposes the medium by its albedo: a simplification of the WebGL
                    // integrator, which scaled only the light collected at its events (decision D12)
                    result.color = vec4f( medium.rgb * ${params.lightScale}, 1.0 );
                    // the kind of event, for getSurfaceRecord, in a field every scene's struct has;
                    // a zero tangent is ignored by the material whatever its w
                    result.tangent = vec4f( 0.0, 0.0, 0.0, f32( indices.y ) );

                    return result;

                }

                return ${sampleTrianglePoint}( barycoord, indices );

            }
        `;

        const mediumSurfaceRecord = wgslTagFn/* wgsl */`
            fn k3dMediumSurfaceRecord(
                material: ${materialStruct},
                vertexData: ${attributesStruct},
                side: f32,
                faceNormal: vec3f,
                view: vec3f,
                blurRoughness: f32,
            ) -> ${surfaceRecordStruct} {

                if ( material.anisotropyRotation != ${MEDIUM_SENTINEL.toFixed(1)} ) {

                    return ${getSurfaceRecord}( material, vertexData, side, faceNormal, view, blurRoughness );

                }

                // a surface event: a rough dielectric along the density gradient, as the WebGL
                // integrator shaded it
                if ( vertexData.tangent.w > 0.5 ) {

                    var surfaceMaterial = material;
                    surfaceMaterial.anisotropyRotation = 0.0;
                    surfaceMaterial.roughness = ${params.roughness};
                    surfaceMaterial.metalness = ${params.metalness};
                    surfaceMaterial.ior = 1.5;
                    surfaceMaterial.transmission = 0.0;

                    var surfaceData = vertexData;
                    surfaceData.normal = vec4f( faceNormal, 0.0 );

                    return ${getSurfaceRecord}( surfaceMaterial, surfaceData, 1.0, faceNormal, view, blurRoughness );

                }

                var surf = ${getSurfaceRecord}( material, vertexData, side, faceNormal, view, blurRoughness );
                surf.volumeParticle = true;

                return surf;

            }
        `;

        bvhData.fns.raycastFirstHit = mediumRaycast;
        bvhData.fns.sampleTrianglePoint = mediumSampleTrianglePoint;
        bvhData.fns.getSurfaceRecord = mediumSurfaceRecord;
    }

    return {
        /**
         * After every setScene: the BVH data is new, and update() put the tracer's own functions back.
         * @param {Object} volume the owner's k3dVolume, or null when the scene has no traced volume
         */
        install(volume, owner) {
            const bvhData = tracer._bvhData;

            params.active.value = 0;

            if (volume && owner) {
                let slot = -1;

                bvhData._getTransformMap(bvhData.bvh).forEach((info) => {
                    if (info.object === owner) {
                        slot = info.slot;
                    }
                });

                if (slot >= 0) {
                    params.ownerSlot.value = slot;
                    params.worldToLocal.value.copy(volume.matrixWorld).invert();
                    params.volume.value = volume.texture;
                    params.interpolate.value = volume.texture.minFilter === THREE.NearestFilter ? 0 : 1;
                    params.transferFunction.value = volume.transferFunction;
                    params.low.value = volume.low;
                    params.high.value = volume.high;
                    params.alphaCoef.value = volume.alphaCoef;
                    params.lightScale.value = Math.max(volume.lightScale, 0.0);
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
                    params.majorant.value = alphaToSigma(
                        volume.alphaCoef,
                        transferFunctionMaxAlpha(volume.transferFunction),
                    ) * HEADROOM;
                    params.active.value = 1;
                }
            }

            this.updateCamera(tracer.camera);
            wrap(bvhData);
            // the trace kernels are flagged only here; rebuild() recompiles the material kernel alone
            tracer._pathTracer.setBVHData(bvhData);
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
    };
};

module.exports.createMediumOwner = createMediumOwner;
module.exports.MEDIUM_SENTINEL = MEDIUM_SENTINEL;
module.exports.alphaToSigma = alphaToSigma;
