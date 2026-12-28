// GTAO and the Poisson denoiser of three's examples (GTAOShader, PoissonDenoiseShader), ported 1:1
// to TSL for the advanced renderer. The arithmetic runs in WebGL's bottom-up uv, as the GLSL did,
// so the noise tiles and the disk land on the same pixels; textures are read through toTex().
const THREE = require('three');

const {
    Fn, If, Discard, vec2, vec3, vec4, float, int, ivec2, abs, max, pow, sqrt, acos, cos, sin,
    clamp, mix, dot, cross, normalize, length, select, uniform, texture, screenUV, screenCoordinate,
    screenSize, positionView,
} = THREE.TSL;

const placeholder = new THREE.DataTexture(new Float32Array([1, 1, 1, 1]), 1, 1, THREE.RGBAFormat, THREE.FloatType);

placeholder.needsUpdate = true;

// view-space z of the fragment, negative in front of the camera; the target is cleared to +1.
// Not window depth: at K3D's near/far ratio it spans a few float ulps across a face, and the
// normals reconstructed from it were noise (the WebGL build read a logarithmic gl_FragCoord.z)
const prepassDepth = () => positionView.z;

// bottom-up uv of this fragment, and its texel coordinate on a render target
const glUv = () => vec2(screenUV.x, screenUV.y.oneMinus());
const toTex = (uv) => vec2(uv.x, uv.y.oneMinus());

// the prepass .r: view z, .g: 0 for a mesh (2 volume shell, 3 + glow for a glowing surface)
function aoDepthOutput(marker) {
    return vec4(prepassDepth(), marker === undefined ? float(0.0) : marker, 0.0, 1.0);
}

function createDepthHelpers(tDepth, resolution, projectionInverse, far) {
    // where this pixel's ray reaches the view z: the far point of the ray scaled, which keeps
    // float precision at the surface rather than at the far plane
    const viewPosition = Fn(([uv, viewZ]) => {
        const farPoint = projectionInverse.mul(vec4(uv.mul(2.0).sub(1.0), 1.0, 1.0));
        const ray = farPoint.xyz.div(farPoint.w);
        // the background (the +1 clear) is the far plane, as the window depth 1 used to be;
        // taken as is it lands behind the camera and occludes everything near it. The far
        // plane is the scene camera's, a uniform: the quad these passes draw with has its own
        const z = select(viewZ.lessThan(0.0), viewZ, far.negate());

        return ray.mul(z.div(ray.z));
    });

    const getDepth = (uv) => tDepth.sample(toTex(uv)).level(0).x;

    // texelFetch at a bottom-up pixel
    const fetchDepth = (p) => tDepth.load(ivec2(p.x, int(resolution.y).sub(1).sub(p.y))).x;

    const normalFromDepth = (uv) => {
        const p = ivec2(uv.mul(resolution)).toVar();
        const f = (dx, dy) => fetchDepth(p.add(ivec2(dx, dy))).toVar();
        const c0 = f(0, 0);
        const l2 = f(-2, 0);
        const l1 = f(-1, 0);
        const r1 = f(1, 0);
        const r2 = f(2, 0);
        const b2 = f(0, -2);
        const b1 = f(0, -1);
        const t1 = f(0, 1);
        const t2 = f(0, 2);
        const dl = abs(l1.mul(2.0).sub(l2).sub(c0));
        const dr = abs(r1.mul(2.0).sub(r2).sub(c0));
        const db = abs(b1.mul(2.0).sub(b2).sub(c0));
        const dt = abs(t1.mul(2.0).sub(t2).sub(c0));
        const ce = viewPosition(uv, c0).toVar();
        const dx = vec2(float(1.0).div(resolution.x), 0.0);
        const dy = vec2(0.0, float(1.0).div(resolution.y));
        const dpdx = select(
            dl.lessThan(dr),
            ce.sub(viewPosition(uv.sub(dx), l1)),
            ce.negate().add(viewPosition(uv.add(dx), r1)),
        );
        const dpdy = select(
            db.lessThan(dt),
            ce.sub(viewPosition(uv.sub(dy), b1)),
            ce.negate().add(viewPosition(uv.add(dy), t1)),
        );

        return normalize(cross(dpdx, dpdy));
    };

    return { viewPosition, getDepth, normalFromDepth };
}

/**
 * GTAO with normals from depth (NORMAL_VECTOR_TYPE 0), SAMPLES 16: 3 directions x 6 steps,
 * distanceExponent and distanceFallOff 1.
 */
function createGTAOMaterial(noiseTexture) {
    const u = {
        tDepth: texture(placeholder),
        tNoise: texture(noiseTexture),
        resolution: uniform(new THREE.Vector2(1, 1)),
        cameraProjectionMatrix: uniform(new THREE.Matrix4()),
        cameraProjectionMatrixInverse: uniform(new THREE.Matrix4()),
        cameraFar: uniform(1.0),
        radius: uniform(0.25),
        thickness: uniform(1.0),
        scale: uniform(1.0),
    };
    const noiseSize = noiseTexture.image.width;
    const helpers = createDepthHelpers(u.tDepth, u.resolution, u.cameraProjectionMatrixInverse, u.cameraFar);
    const { viewPosition, getDepth, normalFromDepth } = helpers;
    const DIRECTIONS = 3;
    const STEPS = 6;

    const sceneUvAndDepth = (view) => {
        const clip = u.cameraProjectionMatrix.mul(vec4(view, 1.0));
        const uv = clip.xy.div(clip.w).mul(0.5).add(0.5).toVar();

        return vec3(uv, getDepth(uv));
    };

    const fragment = Fn(() => {
        const uv = glUv().toVar();
        const depth = getDepth(uv).toVar();

        If(depth.greaterThanEqual(0.0), () => {
            Discard();
        });

        const viewPos = viewPosition(uv, depth).toVar();
        const viewNormal = normalFromDepth(uv).toVar();
        const noiseTexel = u.tNoise.sample(uv.mul(u.resolution).div(noiseSize)).level(0).toVar();
        const randomVec = noiseTexel.xyz.mul(2.0).sub(1.0);
        const tangent = normalize(vec3(randomVec.xy, 0.0)).toVar();
        const bitangent = vec3(tangent.y.negate(), tangent.x, 0.0).toVar();
        const sampleW = noiseTexel.w.mul(0.5).add(0.5);
        const viewDir = normalize(viewPos.negate()).toVar();
        const ao = float(0.0).toVar();

        for (let i = 0; i < DIRECTIONS; ++i) {
            const angle = (i / DIRECTIONS) * Math.PI;
            const sampleDir = normalize(tangent.mul(Math.cos(angle)).add(bitangent.mul(Math.sin(angle)))).toVar();
            const sliceBitangent = normalize(cross(sampleDir, viewDir)).toVar();
            const sliceTangent = cross(sliceBitangent, viewDir);
            const normalInSlice = normalize(viewNormal.sub(sliceBitangent.mul(dot(viewNormal, sliceBitangent))))
                .toVar();
            const tangentToNormalInSlice = cross(normalInSlice, sliceBitangent).toVar();
            const cosX = dot(viewDir, tangentToNormalInSlice).toVar();
            const cosY = dot(viewDir, tangentToNormalInSlice.negate()).toVar();

            for (let j = 0; j < STEPS; ++j) {
                const offset = sampleDir.mul(u.radius).mul(sampleW).mul((j + 1) / STEPS).toVar();
                const falloff = 2.0 / (j + 2);

                [[1, cosX], [-1, cosY]].forEach(([sign, cosH]) => {
                    const s = sceneUvAndDepth(viewPos.add(offset.mul(sign))).toVar();
                    const delta = viewPosition(s.xy, s.z).sub(viewPos).toVar();

                    If(abs(delta.z).lessThan(u.thickness), () => {
                        // not normalize(): a sample on this very texel has no direction, and the
                        // NaN that GLSL's max() swallowed survives in WGSL as a black pixel
                        const sampleCos = dot(viewDir, delta).div(max(length(delta), 1e-4));

                        cosH.addAssign(max(0.0, sampleCos.sub(cosH).mul(falloff)));
                    });
                });
            }

            // rounding past 1 would put NaN into sqrt and acos
            cosX.assign(clamp(cosX, -1.0, 1.0));
            cosY.assign(clamp(cosY, -1.0, 1.0));

            const sinX = sqrt(float(1.0).sub(cosX.mul(cosX)));
            const sinY = sqrt(float(1.0).sub(cosY.mul(cosY)));
            const nx = dot(normalInSlice, sliceTangent);
            const ny = dot(normalInSlice, viewDir);
            const nxb = acos(cosY).sub(acos(cosX)).add(sinX.mul(cosX)).sub(sinY.mul(cosY))
                .mul(0.5);
            const nyb = float(2.0).sub(cosX.mul(cosX)).sub(cosY.mul(cosY)).mul(0.5);

            ao.addAssign(nx.mul(nxb).add(ny.mul(nyb)));
        }

        const result = pow(clamp(ao.div(DIRECTIONS), 0.0, 1.0), u.scale);

        return vec4(vec3(result), 1.0);
    })();

    return { material: passMaterial(fragment), uniforms: u };
}

/**
 * The Poisson denoiser with normals from depth, 16 samples on 2 rings with radius exponent 2.
 */
function createPoissonDenoiseMaterial(noiseTexture) {
    const u = {
        tDiffuse: texture(placeholder),
        tDepth: texture(placeholder),
        tNoise: texture(noiseTexture),
        resolution: uniform(new THREE.Vector2(1, 1)),
        cameraProjectionMatrixInverse: uniform(new THREE.Matrix4()),
        cameraFar: uniform(1.0),
        depthPhi: uniform(5.0),
    };
    const lumaPhi = 10.0;
    const normalPhi = 3.0;
    const radius = 8.0;
    const noiseSize = noiseTexture.image.width;
    const samples = [];

    for (let i = 0; i < 16; i++) {
        const angle = (2 * Math.PI * 2 * i) / 16;

        samples.push([Math.cos(angle), Math.sin(angle), (i / 15) ** 2]);
    }

    const helpers = createDepthHelpers(u.tDepth, u.resolution, u.cameraProjectionMatrixInverse, u.cameraFar);
    const { viewPosition, getDepth, normalFromDepth } = helpers;
    const luminance = (c) => dot(vec3(0.2125, 0.7154, 0.0721), c);

    const fragment = Fn(() => {
        const uv = glUv().toVar();
        const depth = getDepth(uv).toVar();
        const viewNormal = normalFromDepth(uv).toVar();

        If(depth.greaterThanEqual(0.0).or(dot(viewNormal, viewNormal).equal(0.0)), () => {
            Discard();
        });

        const texel = u.tDiffuse.sample(toTex(uv)).level(0).toVar();
        const center = texel.rgb;
        const viewPos = viewPosition(uv, depth).toVar();
        const noise = u.tNoise.sample(uv.mul(u.resolution).div(noiseSize)).level(0).x.mul(2.0 * Math.PI).toVar();
        const nx = sin(noise).toVar();
        const ny = cos(noise).toVar();
        const totalWeight = float(1.0).toVar();
        const denoised = texel.rgb.toVar();

        samples.forEach(([sx, sy, sz]) => {
            const scale = 1.0 + sz * (radius - 1.0);
            const base = vec2(sx * scale, sy * scale).div(u.resolution);
            // mat2(nx, -ny, nx, ny) * base
            const offset = vec2(nx.mul(base.x).add(nx.mul(base.y)), ny.negate().mul(base.x).add(ny.mul(base.y)));
            const sampleUv = uv.add(offset).toVar();
            const neighbor = u.tDiffuse.sample(toTex(sampleUv)).level(0).rgb.toVar();
            const sampleDepth = getDepth(sampleUv);
            const sampleNormal = normalFromDepth(sampleUv);
            const viewPosSample = viewPosition(sampleUv, sampleDepth);
            const normalSimilarity = pow(max(dot(viewNormal, sampleNormal), 0.0), normalPhi);
            const lumaDiff = abs(luminance(neighbor).sub(luminance(center)));
            const lumaSimilarity = max(float(1.0).sub(lumaDiff.div(lumaPhi)), 0.0);
            const depthDiff = abs(dot(viewPos.sub(viewPosSample), viewNormal));
            const depthSimilarity = max(float(1.0).sub(depthDiff.div(u.depthPhi)), 0.0);
            const w = lumaSimilarity.mul(depthSimilarity).mul(normalSimilarity).toVar();

            denoised.addAssign(neighbor.mul(w));
            totalWeight.addAssign(w);
        });

        If(totalWeight.greaterThan(0.0), () => {
            denoised.divAssign(totalWeight);
        });

        return vec4(denoised, 1.0);
    })();

    return { material: passMaterial(fragment), uniforms: u };
}

/**
 * Multiplies the frame by the AO buffer: volume shells take the shell-only AO, floored; a glowing
 * surface is spared by how much it glows. uvScale/uvBias map this fragment into the full-frame
 * buffer (strip and jittered screenshot targets).
 */
function createOverlayMaterial() {
    const u = {
        tAO: texture(placeholder),
        tAOVol: texture(placeholder),
        tDepth: texture(placeholder),
        uvScale: uniform(new THREE.Vector2(1, 1)),
        uvBias: uniform(new THREE.Vector2(0, 0)),
    };

    // built without a volume, tAOVol === tAO would be merged into one binding (see depthPeel.js)
    [u.tAO, u.tAOVol, u.tDepth].forEach((node) => {
        node.mergeable = false;
    });

    const fragment = Fn(() => {
        const fragCoord = vec2(screenCoordinate.x, screenSize.y.sub(screenCoordinate.y));
        const uv = toTex(fragCoord.mul(u.uvScale).add(u.uvBias)).toVar();

        return vec4(vec3(aoAt(u, uv)), 1.0);
    })();

    const material = passMaterial(fragment);

    material.transparent = true;
    material.blending = THREE.CustomBlending;
    material.blendEquation = THREE.AddEquation;
    material.blendEquationAlpha = THREE.AddEquation;
    material.blendSrc = THREE.ZeroFactor;
    material.blendDst = THREE.SrcColorFactor;
    material.blendSrcAlpha = THREE.ZeroFactor;
    material.blendDstAlpha = THREE.OneFactor;

    return { material, uniforms: u };
}

// the AO a geometry pixel takes, at a texel coordinate of the full-frame buffers
function aoAt(u, uv) {
    const ao = u.tAO.sample(uv).r.toVar();
    const marker = u.tDepth.sample(uv).g.toVar();

    If(marker.greaterThan(2.5), () => {
        ao.assign(mix(ao, 1.0, clamp(marker.sub(3.0), 0.0, 1.0)));
    }).ElseIf(marker.greaterThan(1.5), () => {
        ao.assign(max(u.tAOVol.sample(uv).r, 0.4));
    });

    return ao;
}

function passMaterial(fragment) {
    const material = new THREE.NodeMaterial();

    material.fragmentNode = fragment;
    material.depthTest = false;
    material.depthWrite = false;
    material.blending = THREE.NoBlending;

    return material;
}

module.exports = {
    prepassDepth,
    aoDepthOutput,
    createGTAOMaterial,
    createPoissonDenoiseMaterial,
    createOverlayMaterial,
    placeholder,
    toTex,
    aoAt,
};
