// The ray marchers of Volume and MIP in TSL: the GLSL they replace ported 1:1, with the parts both
// shaders had copied (box, rotation, peel segments, clipping, gradient, light) written once.
const THREE = require('three');
const { brdfGGX, envIrradianceAt, MAX_DIR_LIGHTS } = require('./lightingNodes');
const { scaleToRange } = require('./nodes');

const { TSL } = THREE;
const {
    Fn, If, Loop, Break, Continue, vec2, vec3, vec4, float, int, uniform, uniformArray, texture,
    texture3D, select, max, min, dot, cross, normalize, length, clamp, mix, pow, floor, ceil, mod,
    screenUV, screenCoordinate, screenSize, modelViewMatrix,
    cameraProjectionMatrix, cameraViewMatrix, varying,
} = TSL;

const RECIPROCAL_PI = 0.3183098861837907;
const MAX_CLIP_PLANES = 8;
// the most samples a ray through a chunked volume is cut into
const MAX_CHUNKED_SAMPLES = 8192;
// under any data: a hole of a chunked volume, and what filtering makes of its rim
const NO_DATA = -1e30;
const LUMA = [0.2126, 0.7152, 0.0722];

function dataTexture(value) {
    const data = new Float32Array([value, value, value, 1]);
    const t = new THREE.DataTexture(data, 1, 1, THREE.RGBAFormat, THREE.FloatType);

    t.needsUpdate = true;

    return t;
}

const dummyNear = dataTexture(0.0);
const dummyFar = dataTexture(1.0);

const emptyMask = new THREE.Data3DTexture(new Uint8Array(1), 1, 1, 1);

emptyMask.format = THREE.RedFormat;
emptyMask.needsUpdate = true;

const emptyShadow = new THREE.DataTexture(new Uint8Array(4), 1, 1);

emptyShadow.needsUpdate = true;

/**
 * The segment bounds the depth peel hands the marchers (#277), shared by every volume of a
 * world. A null texture is the near plane (near) or "no bound" (far).
 */
function createVolumePeelNodes() {
    const near = texture(dummyNear);
    const far = texture(dummyFar);

    return {
        segment: uniform(0, 'int'),
        near,
        far,
        nearTexture: {
            get value() {
                return near.value;
            },
            set value(v) {
                near.value = v || dummyNear;
            },
        },
        farTexture: {
            get value() {
                return far.value;
            },
            set value(v) {
                far.value = v || dummyFar;
            },
        },
        invProjection: uniform(new THREE.Matrix4()),
        invView: uniform(new THREE.Matrix4()),
    };
}

// p rotated about t by the quaternion q
// a point of the world in marching space: the box without its rotation, centred at zero
function toMarchingSpace(pos, t, q) {
    const p = pos.sub(t);

    return p.add(cross(cross(p, q.xyz).add(p.mul(q.w)), q.xyz).mul(2.0));
}

// the slab test of the GLSL, with the corner picked by the sign of the inverse direction
function intersectBox(origin, direction, aabbMin, aabbMax) {
    const inv = vec3(1.0).div(direction).toVar();
    const lo = (axis) => select(inv[axis].lessThan(0.0), aabbMax[axis], aabbMin[axis]);
    const hi = (axis) => select(inv[axis].lessThan(0.0), aabbMin[axis], aabbMax[axis]);
    const slab = (axis, bound) => bound(axis).sub(origin[axis]).mul(inv[axis]);

    const tmin = max(max(slab('x', lo), slab('y', lo)), slab('z', lo)).toVar();
    const tmax = min(min(slab('x', hi), slab('y', hi)), slab('z', hi)).toVar();

    return { tmin, tmax };
}

/**
 * The global clipping planes in the object's local space, refreshed before each draw. A sample
 * is cut where any plane has it on its negative side - what three's union clipping does, per
 * sample instead of per fragment (the box itself is never cut).
 */
function createClipPlanes(K3D, object) {
    const planes = [];

    for (let i = 0; i < MAX_CLIP_PLANES; i++) {
        planes.push(new THREE.Vector4());
    }

    const planesNode = uniformArray(planes, 'vec4');
    const countNode = uniform(0, 'int');
    const plane = new THREE.Plane();
    const inverse = new THREE.Matrix4();
    let warned = false;

    function refresh(target) {
        const world = K3D.parameters.clippingPlanes || [];

        if (world.length > MAX_CLIP_PLANES && !warned) {
            warned = true;
            console.warn(`K3D: a volume is cut by the first ${MAX_CLIP_PLANES} clipping planes only`);
        }

        inverse.copy(target.matrixWorld).invert();

        const count = Math.min(world.length, MAX_CLIP_PLANES);

        for (let i = 0; i < count; i++) {
            plane.normal.fromArray(world[i]);
            plane.constant = world[i][3];
            plane.applyMatrix4(inverse);
            planes[i].set(plane.normal.x, plane.normal.y, plane.normal.z, plane.constant);
        }

        countNode.value = count;
    }

    // a sample at local position p (box space, -0.5..0.5)
    const isClipped = (p) => {
        const clipped = TSL.bool(false).toVar();

        Loop({
            start: 0, end: countNode, type: 'int', condition: '<',
        }, ({ i }) => {
            const pl = planesNode.element(i);

            If(dot(pl.xyz, p).add(pl.w).lessThan(0.0), () => {
                clipped.assign(true);
            });
        });

        return clipped;
    };

    const previous = object.onBeforeRender;

    object.onBeforeRender = function (...args) {
        refresh(object);

        if (previous) {
            previous.apply(this, args);
        }
    };

    return { isClipped, refresh, count: countNode };
}

/**
 * Uniform nodes of one volume, shared by its march, its AO shell and its light map. The
 * objects behind them stay the ones update() and the cinematic proxy write to.
 */
function createVolumeUniforms(values) {
    const rotation4 = new THREE.Vector4();
    const q = values.rotation;

    const nodes = {
        translation: uniform(values.translation),
        scale: uniform(values.scale),
        // the quaternion as a vec4, read off the live object every frame
        rotation: uniform(rotation4).onRenderUpdate(() => rotation4.set(q.x, q.y, q.z, q.w)),
        quaternion: q,
        low: uniform(values.low),
        high: uniform(values.high),
        samples: uniform(values.samples),
        gradientStep: uniform(values.gradientStep),
        roughness: uniform(values.roughness),
        metalness: uniform(values.metalness),
        volume: texture3D(values.volumeTexture),
        // a chunked volume is sampled through its field; a dense one straight off the texture above
        field: values.field || null,
        colormap: texture(values.colormap),
        jitter: texture(values.jitterTexture),
        mask: texture3D(values.mask || emptyMask),
        maskOpacities: uniformArray(Array.from(values.maskOpacities), 'float'),
    };

    if (typeof (values.alphaCoef) !== 'undefined') {
        nodes.alphaCoef = uniform(values.alphaCoef);
    }

    if (typeof (values.lightScale) !== 'undefined') {
        nodes.lightScale = uniform(values.lightScale);
    }

    return nodes;
}

// the contract update(), onRemove() and the cinematic proxy read: name -> { value }
function uniformsContract(u, extra) {
    const maskOpacities = u.maskOpacities;
    const contract = {
        translation: u.translation,
        scale: u.scale,
        // update() decomposes the model matrix into this very quaternion
        rotation: { value: u.quaternion },
        low: u.low,
        high: u.high,
        samples: u.samples,
        gradient_step: u.gradientStep,
        roughness: u.roughness,
        metalness: u.metalness,
        volumeTexture: u.volume,
        colormap: u.colormap,
        jitterTexture: u.jitter,
        mask: {
            get value() {
                return u.mask.value === emptyMask ? null : u.mask.value;
            },
            set value(v) {
                u.mask.value = v || emptyMask;
            },
        },
        maskOpacities: {
            get value() {
                return maskOpacities.array;
            },
            set value(v) {
                for (let i = 0; i < maskOpacities.array.length; i++) {
                    maskOpacities.array[i] = v[i] || 0;
                }
            },
        },
    };

    if (u.alphaCoef) {
        contract.alpha_coef = u.alphaCoef;
    }

    if (u.lightScale) {
        contract.light_scale = u.lightScale;
    }

    return Object.assign(contract, extra || {});
}

// by its bits: shader compilers may assume there is no NaN and fold value != value away
function isNaNValue(value) {
    return TSL.floatBitsToUint(value).bitAnd(TSL.uint(0x7fffffff)).greaterThan(TSL.uint(0x7f800000));
}

function sampleScalar(u, pos, rgb) {
    const s = u.field ? u.field.sample(pos) : u.volume.sample(pos).level(0);

    return rgb ? dot(s.rgb, vec3(...LUMA)) : s.x;
}

function maskOpacityAt(u, pos) {
    // rounded: a unorm k/255 times 255 can land a hair under k and truncate to the next label
    return u.maskOpacities.element(int(u.mask.sample(pos).level(0).r.mul(255.0).add(0.5)));
}

// a masked value fades towards zero, or towards the bottom of a window that reaches below it
function fadeScalar(u, value, opacity, opts) {
    const bottom = opts.rgb ? float(0.0) : min(0.0, min(u.low, u.high));

    return mix(bottom, value, opacity);
}

function maskedScalar(u, pos, opts) {
    const v = sampleScalar(u, pos, opts.rgb);

    return opts.mask ? fadeScalar(u, v, maskOpacityAt(u, pos), opts) : v;
}

// minus the gradient; zero on a saturated plateau, where normalize(0) would be NaN. A maximum
// falls off both ways: there only the difference across it (opts.central) favours no side
function volumeNormal(u, px, pos, opts) {
    // a fraction of the mean edge, so the same length in the world along every axis
    const step = dot(TSL.abs(u.scale), vec3(1.0 / 3.0)).mul(u.gradientStep).div(u.scale).toVar();
    const slope = (o) => (opts.central ? maskedScalar(u, pos.sub(o), opts) : px)
        .sub(maskedScalar(u, pos.add(o), opts));
    const gradient = vec3(
        slope(vec3(step.x, 0.0, 0.0)),
        slope(vec3(0.0, step.y, 0.0)),
        slope(vec3(0.0, 0.0, step.z)),
    ).toVar();
    const normal = vec3(0.0).toVar();

    // against the window, or data in small units would count as flat; an RGB volume has none
    if (!opts.rgb) {
        const range = TSL.abs(u.high.sub(u.low));

        gradient.divAssign(select(range.greaterThan(0.0), range, float(1.0)));
    }

    If(dot(gradient, gradient).greaterThanEqual(1e-20), () => {
        normal.assign(normalize(gradient));
    });

    return normal;
}

// window z of a peel layer -> distance along the ray in marching space (the rotation is an
// isometry, so t carries over from world unchanged)
function peelT(peel, depthNode, u, origin, dir, noHitT) {
    return Fn((args, builder) => {
        const z = depthNode.sample(screenUV).r.toVar();
        const result = float(noHitT).toVar();
        const webgpu = builder.renderer.coordinateSystem === THREE.WebGPUCoordinateSystem;
        // the peel stores standard window depth; a reversed projection maps it to 1 - z
        const reversed = builder.renderer.reversedDepthBuffer === true;
        let ndcZ = webgpu ? z : z.mul(2.0).sub(1.0);

        if (reversed) {
            ndcZ = z.oneMinus();
        }

        If(z.lessThan(1.0), () => {
            const ndc = vec4(
                screenUV.x.mul(2.0).sub(1.0),
                screenUV.y.oneMinus().mul(2.0).sub(1.0),
                ndcZ,
                1.0,
            );
            const view = peel.invProjection.mul(ndc).toVar();
            const worldPos = peel.invView.mul(view.div(view.w));
            const p = toMarchingSpace(worldPos.xyz, u.translation, u.rotation);

            result.assign(dot(p.sub(origin), dir));
        });

        return result;
    })();
}

// the ray every fragment of the back faces starts: camera and fragment in marching space
function rayOf(u) {
    const inverse = new THREE.Quaternion();
    const boxMatrix = new THREE.Matrix4();
    const eye = new THREE.Vector3();
    const toBox = () => inverse.copy(u.quaternion).conjugate();
    // worked out here in doubles: far from the origin the shader has no digits left for a difference
    const matrix = uniform(boxMatrix).onObjectUpdate(({ object }) => {
        const t = u.translation.value;

        return boxMatrix.makeRotationFromQuaternion(toBox())
            .multiply(new THREE.Matrix4().makeTranslation(-t.x, -t.y, -t.z))
            .multiply(object.matrixWorld);
    });
    const origin = uniform(eye).onObjectUpdate(({ camera }) => eye.setFromMatrixPosition(camera.matrixWorld)
        .sub(u.translation.value).applyQuaternion(toBox()));
    const position = varying(matrix.mul(vec4(TSL.positionGeometry, 1.0)).xyz);
    const direction = normalize(position.sub(origin)).toVar();
    // a mirrored axis has a negative scale and the same box
    const aabbMin = vec3(-0.5).mul(TSL.abs(u.scale));
    const aabbMax = vec3(0.5).mul(TSL.abs(u.scale));

    return { origin, direction, ...intersectBox(origin, direction, aabbMin, aabbMax) };
}

// samples along a ray as `samples` asks for them
function askedSampleCount(u, span) {
    return min(int(length(span).mul(u.samples)), int(u.samples.mul(1.8)));
}

// samples along a ray: what `samples` asks for, and for a chunked volume no fewer than one a voxel
function sampleCountOf(u, span) {
    if (!u.field) {
        return askedSampleCount(u, span);
    }

    const asked = length(span).mul(u.samples);

    return min(int(max(asked, length(span.mul(u.field.nodes.size)))), int(MAX_CHUNKED_SAMPLES));
}

/**
 * Runs body at samples first + delta * i, i < count, of a chunked volume, cell of the chunk grid
 * by cell: the samples of a cell without a chunk are left out when skipEmpty() holds, and
 * emptyCell (if given) runs once for it instead. body gets stop(), which ends the whole walk.
 */
function marchChunks(field, ray, body, emptyCell) {
    const { cellSize, grid } = field.nodes;
    const {
        textcoord, first, delta, count, skipEmpty,
    } = ray;
    const done = TSL.bool(false).toVar();
    const k = int(0).toVar();
    const cell = clamp(floor(first.div(cellSize)), vec3(0.0), grid.sub(1.0)).toVar();
    const still = TSL.abs(delta).lessThan(vec3(1e-12));
    const up = TSL.step(vec3(0.0), delta).toVar();
    const way = up.mul(2.0).sub(1.0).toVar();
    // the sample index at which the ray leaves the cell along each axis, and a cell's worth of it
    const kNext = select(still, vec3(1e20), cell.add(up).mul(cellSize).sub(first).div(delta)).toVar();
    const kDelta = select(still, vec3(1e20), cellSize.div(TSL.abs(delta))).toVar();

    Loop({
        start: 0, end: field.maxCells, type: 'int', condition: '<', name: 'cellStep',
    }, () => {
        const kExit = min(kNext.x, min(kNext.y, kNext.z)).toVar();
        const kEnd = int(clamp(ceil(kExit), 0.0, float(count))).toVar();

        If(kEnd.greaterThan(k), () => {
            If(field.occupied(cell).greaterThan(0.5).or(skipEmpty().not()), () => {
                Loop({
                    start: k, end: kEnd, type: 'int', condition: '<', name: 'sampleIndex',
                }, ({ sampleIndex }) => {
                    textcoord.assign(first.add(delta.mul(float(sampleIndex))));

                    body(() => {
                        done.assign(true);
                        Break();
                    });
                });
            }).Else(() => {
                if (emptyCell) {
                    textcoord.assign(first.add(delta.mul(float(k))));
                    emptyCell();
                }
            });

            k.assign(kEnd);
        });

        If(done.or(k.greaterThanEqual(count)), () => {
            Break();
        });

        If(kNext.x.lessThanEqual(kNext.y).and(kNext.x.lessThanEqual(kNext.z)), () => {
            cell.x.addAssign(way.x);
            kNext.x.addAssign(kDelta.x);
        }).ElseIf(kNext.y.lessThanEqual(kNext.z), () => {
            cell.y.addAssign(way.y);
            kNext.y.addAssign(kDelta.y);
        }).Else(() => {
            cell.z.addAssign(way.z);
            kNext.z.addAssign(kDelta.z);
        });

        If(min(cell.x, min(cell.y, cell.z)).lessThan(0.0)
            .or(cell.x.greaterThanEqual(grid.x))
            .or(cell.y.greaterThanEqual(grid.y))
            .or(cell.z.greaterThanEqual(grid.z)), () => {
            Break();
        });
    });
}

// WebGL's gl_FragCoord: bottom-up
function fragCoordGL() {
    return vec2(screenCoordinate.x, screenSize.y.sub(screenCoordinate.y));
}

// a direction of the marching space in the spaces lights are given in: the environment's in the
// world, the kit's and the plot's own in view space
function lightSpaces(u, direction) {
    const unrotate = vec4(u.rotation.xyz.negate(), u.rotation.w);
    const world = toMarchingSpace(direction, vec3(0.0), unrotate).toVar();

    return { world, view: cameraViewMatrix.mul(vec4(world, 0.0)).xyz.toVar() };
}

// eachLight(direction, colour, normal, viewDir): the three vectors are in the space of that light;
// unrolled: statements after a TSL Loop with a uniform bound were lost from the shader
function sumLights(lights, normal, viewDir, eachLight) {
    for (let i = 0; i < MAX_DIR_LIGHTS; i++) {
        If(lights.dirCount.greaterThan(i), () => {
            eachLight(
                lights.dirDirections.element(i),
                lights.dirColors.element(i).mul(RECIPROCAL_PI),
                normal.view,
                viewDir.view,
            );
        });
    }

    If(lights.envOn.equal(int(1)), () => {
        eachLight(lights.envLightDir, lights.envLightColor.mul(RECIPROCAL_PI), normal.world, viewDir.world);
    });
}

/**
 * The Volume march (Volume.fragment.glsl). aoPass returns { color, depth } of the occluder shell
 * instead of the composited colour.
 */
function createVolumeMarch(K3D, u, clip, opts) {
    const lights = K3D.getWorld().k3dLightNodes;
    const peel = K3D.getWorld().k3dVolumePeel;
    const { aoPass } = opts;
    const march = Fn(() => {
        // declared in here and returned: since r187 a var is scoped to the Fn that first builds it
        const outDepth = float(0.999999).toVar('k3dVolumeDepth');
        const jitter = u.jitter.sample(fragCoordGL().div(64.0)).level(0).r;
        const ray = rayOf(u);
        const value = vec4(0.0).toVar();
        const tBox = max(0.0, ray.tmin).toVar();
        // the sampling grid is anchored to the whole box, never to the segment - every
        // segmentation samples identical positions, so layer joints cannot seam
        const gridStart = ray.origin.add(ray.direction.mul(tBox)).div(u.scale).add(0.5)
            .toVar();
        const gridSpan = ray.origin.add(ray.direction.mul(ray.tmax)).div(u.scale)
            .add(0.5)
            .sub(gridStart)
            .toVar();
        const totalCount = max(sampleCountOf(u, gridSpan), int(1)).toVar();
        const delta = gridSpan.div(float(totalCount)).toVar();
        const tStep = ray.tmax.sub(tBox).div(float(totalCount)).toVar();
        // no jitter in the AO pass: a per-pixel noisy shell depth reads as micro-cliffs to GTAO
        const jitterOffset = (aoPass ? float(0.5) : jitter.mul(0.98).add(0.01)).toVar();
        const kMin = int(0).toVar();
        const kMax = totalCount.sub(1).toVar();

        if (!aoPass) {
            If(peel.segment.equal(1), () => {
                // sample k sits at t = tBox + (k - jitterOffset) * tStep; a boundary sample
                // belongs to the next segment (>= near, < far), so nothing is counted twice
                const tNear = peelT(peel, peel.near, u, ray.origin, ray.direction, -1.0);
                const tFar = peelT(peel, peel.far, u, ray.origin, ray.direction, -1.0);

                If(tNear.lessThan(0.0), () => {
                    kMax.assign(-1);
                }).Else(() => {
                    kMin.assign(max(int(0), int(ceil(min(tNear, ray.tmax).sub(tBox).div(tStep).add(jitterOffset)))));
                });

                If(tFar.greaterThanEqual(0.0), () => {
                    const kFar = ceil(min(tFar, ray.tmax).sub(tBox).div(tStep).add(jitterOffset));

                    kMax.assign(min(kMax, int(kFar).sub(1)));
                });
            });
        }

        const sampleCount = max(kMax.sub(kMin).add(1), int(0)).toVar();
        const textcoord = gridStart.add(delta.mul(float(kMin).sub(jitterOffset))).sub(delta).toVar();
        const step = length(delta).toVar();
        // the highlight is weighed per sample: a chunked march keeps the weight `samples` gives
        const lightStep = u.field
            ? length(gridSpan).div(float(max(askedSampleCount(u, gridSpan), int(1)))).toVar()
            : step;
        const prevAlpha = float(0.0).toVar();
        const found = TSL.bool(false).toVar();
        const shadow = float(0.0).toVar();
        const viewDir = aoPass ? null : lightSpaces(u, ray.direction.negate());
        const sliceCount = opts.shadow ? u.lightMapRenderTargetSize.div(u.lightMapSize.xy) : null;

        // one sample; stop() ends the march
        const sampleAt = (stop) => {
            If(clip.isClipped(textcoord.sub(0.5)), () => {
                Continue();
            });

            const sampled = (u.field ? u.field.sample(textcoord) : u.volume.sample(textcoord).level(0)).toVar();
            const px = (opts.rgb ? dot(sampled.rgb, vec3(...LUMA)) : sampled.x).toVar();
            // an RGB volume has no window: the ramp spans luminance 0..1
            const scaledPx = (opts.rgb ? px : scaleToRange(px, u.low, u.high)).toVar();

            If(scaledPx.greaterThan(0.0).and(px.greaterThan(NO_DATA)), () => {
                const maskOpacity = (opts.mask ? maskOpacityAt(u, textcoord) : float(1.0)).toVar();

                If(maskOpacity.greaterThan(0.0), () => {
                    if (opts.shadow) {
                        const tap = (o) => getShadow(u, textcoord.add(o), sliceCount);
                        const lx = float(1.0).div(u.lightMapSize.x);
                        const ly = float(1.0).div(u.lightMapSize.y);
                        const lz = float(1.0).div(u.lightMapSize.z);

                        shadow.assign(tap(vec3(0.0))
                            .add(tap(vec3(lx, 0.0, 0.0))).add(tap(vec3(lx.negate(), 0.0, 0.0)))
                            .add(tap(vec3(0.0, ly, 0.0)))
                            .add(tap(vec3(0.0, ly.negate(), 0.0)))
                            .add(tap(vec3(0.0, 0.0, lz)))
                            .add(tap(vec3(0.0, 0.0, lz.negate())))
                            .div(7.0));
                    }

                    scaledPx.assign(min(scaledPx, 0.99));

                    const ramp = u.colormap.sample(vec2(scaledPx, 0.5)).level(0);
                    const pxColor = (opts.rgb ? vec4(sampled.rgb, ramp.a) : vec4(ramp)).toVar();

                    pxColor.a.assign(float(1.0).sub(pow(float(1.0).sub(pxColor.a), step.mul(u.alphaCoef))));
                    pxColor.a.mulAssign(float(1.0).sub(value.a));
                    pxColor.a.mulAssign(maskOpacity);

                    // straight colour, kept for the metal tint before the premultiply
                    const baseColor = vec3(pxColor.rgb).toVar();

                    pxColor.rgb.mulAssign(pxColor.a);

                    if (!aoPass) {
                        If(pxColor.a.greaterThan(0.0), () => {
                            const shaded = opts.mask ? fadeScalar(u, px, maskOpacity, opts) : px;
                            const normal = lightSpaces(u, volumeNormal(u, shaded, textcoord, opts));
                            const irradiance = lights.ambient.add(envIrradianceAt(lights, normal.world));
                            const added = irradiance.mul(RECIPROCAL_PI).toVar();
                            const specular = vec3(0.0).toVar();
                            // vars, not expressions: TSL builds a shared expression once, inside
                            // the first branch that uses it, and the other branches read it unset
                            const f0 = mix(vec3(0.04), baseColor, u.metalness).toVar();
                            const rough = max(u.roughness, 0.0525).toVar();
                            const lit = float(1.0).sub(shadow).toVar();
                            const specularWeight = scaledPx.mul(0.01).div(lightStep).mul(pxColor.a).mul(lit)
                                .toVar();

                            sumLights(lights, normal, viewDir, (dir, color, n, v) => {
                                const intensity = clamp(dot(dir, n), 0.0, 1.0).toVar();

                                added.addAssign(color.mul(intensity.mul(0.8).add(0.2)).mul(lit));
                                const ggx = brdfGGX(dir, v, n, f0, 1.0, rough);

                                specular.addAssign(color.mul(intensity).mul(ggx)
                                    .mul(specularWeight));
                            });

                            // no (1 - metalness) on the body: metalness tints and strengthens
                            // the highlights instead of going black
                            pxColor.rgb.assign(pxColor.rgb.mul(added).add(specular));
                        });
                    }

                    value.addAssign(pxColor);

                    if (aoPass) {
                        If(value.a.greaterThanEqual(0.5), () => {
                            // the occluder shell: where accumulated opacity crosses one half,
                            // interpolated within the step - a quantised depth reads as cliffs
                            const kT = float(0.5).sub(prevAlpha).div(max(value.a.sub(prevAlpha), 1e-6));
                            const shellPos = textcoord.sub(delta.mul(float(1.0).sub(clamp(kT, 0.0, 1.0))));

                            outDepth.assign(modelViewMatrix.mul(vec4(shellPos.sub(0.5), 1.0)).z);
                            found.assign(true);
                            stop();
                        });

                        prevAlpha.assign(value.a);
                    }

                    If(value.a.greaterThanEqual(0.99), () => {
                        value.a.assign(1.0);
                        stop();
                    });
                });
            });
        };

        if (u.field) {
            const fillUnseen = scaleToRange(u.field.nodes.empty, u.low, u.high).lessThanEqual(0.0).toVar();

            // cells without a chunk hold the fill value: skipped unless the window shows it
            marchChunks(u.field, {
                textcoord,
                first: textcoord.add(delta).toVar(),
                delta,
                count: sampleCount,
                skipEmpty: () => fillUnseen,
            }, sampleAt);
        } else {
            Loop({
                start: 0, end: sampleCount, type: 'int', condition: '<',
            }, () => {
                textcoord.addAssign(delta);
                sampleAt(() => Break());
            });
        }

        return aoPass ? vec2(TSL.select(found, 1.0, 0.0), outDepth) : value;
    });

    return { march };
}

// the light map: slices of the volume's transmittance towards the light, tiled into a 2D target
function getShadow(u, textcoord, sliceCount) {
    const zidx1 = floor(textcoord.z.mul(u.lightMapSize.z));
    const zidx2 = ceil(textcoord.z.mul(u.lightMapSize.z));
    const within = vec2(textcoord.x.div(sliceCount.x), textcoord.y.div(sliceCount.y));
    const tile = (zidx) => vec2(
        floor(mod(zidx, sliceCount.x)).mul(u.lightMapSize.x).div(u.lightMapRenderTargetSize.x),
        floor(zidx.div(sliceCount.x)).mul(u.lightMapSize.y).div(u.lightMapRenderTargetSize.y),
    ).add(within);
    // a render target: the GL uv above is bottom-up
    const at = (uv) => u.shadowTexture.sample(vec2(uv.x, uv.y.oneMinus())).level(0).r;

    return mix(at(tile(zidx1)), at(tile(zidx2)), textcoord.z.mul(u.lightMapSize.z).sub(zidx1));
}

/**
 * The MIP march (MIP.fragment.glsl): the maximum along the ray, shaded once at that voxel.
 */
function createMIPMarch(K3D, u, clip, opts) {
    const lights = K3D.getWorld().k3dLightNodes;
    const peel = K3D.getWorld().k3dVolumePeel;
    const { aoPass } = opts;
    const march = Fn(() => {
        const outDepth = float(0.999999).toVar('k3dMipDepth');
        const jitter = u.jitter.sample(fragCoordGL().div(64.0)).level(0).r;
        const ray = rayOf(u);
        const px = float(-3.402823466e+38).toVar();
        const pxColor = vec4(0.0).toVar();
        const textcoordEnd = TSL.positionGeometry.add(0.5).toVar();
        const span = ray.tmax.sub(max(0.0, ray.tmin));
        const textcoordStart = textcoordEnd.sub(span.mul(ray.direction).div(u.scale)).toVar();
        const delta = textcoordEnd.sub(textcoordStart).toVar();
        const sampleCount = sampleCountOf(u, delta).toVar();

        delta.divAssign(float(sampleCount));

        if (aoPass) {
            textcoordStart.subAssign(delta.mul(0.5));
        } else {
            const jitterOffset = jitter.mul(0.98).add(0.01).toVar();

            textcoordStart.subAssign(delta.mul(jitterOffset));

            If(peel.segment.equal(1), () => {
                // sample k sits at t = tRayStart + (k - jitterOffset) * tStep, as in the Volume march
                const tRayStart = max(0.0, ray.tmin).toVar();
                const tStep = ray.tmax.sub(tRayStart).div(float(sampleCount)).toVar();
                const tNear = peelT(peel, peel.near, u, ray.origin, ray.direction, -1.0);
                const tFar = peelT(peel, peel.far, u, ray.origin, ray.direction, -1.0);
                const kMin = int(0).toVar();
                const kMax = sampleCount.sub(1).toVar();

                If(tNear.lessThan(0.0), () => {
                    kMax.assign(-1);
                }).Else(() => {
                    const kNear = ceil(min(tNear, ray.tmax).sub(tRayStart).div(tStep).add(jitterOffset));

                    kMin.assign(max(int(0), int(kNear)));
                });

                If(tFar.greaterThanEqual(0.0), () => {
                    const kFar = ceil(min(tFar, ray.tmax).sub(tRayStart).div(tStep).add(jitterOffset));

                    kMax.assign(min(kMax, int(kFar).sub(1)));
                });

                textcoordStart.addAssign(delta.mul(float(kMin)));
                sampleCount.assign(max(kMax.sub(kMin).add(1), int(0)));
            });
        }

        const textcoord = textcoordStart.sub(delta).toVar();
        const maxTextcoord = vec3(textcoord).toVar();
        // the value past which nothing changes, whichever way round the range is given
        const top = max(u.low, u.high).toVar();

        // one sample; stop() ends the march
        const sampleAt = (stop) => {
            If(clip.isClipped(textcoord.sub(0.5)), () => {
                Continue();
            });

            const maskOpacity = (opts.mask ? maskOpacityAt(u, textcoord) : float(1.0)).toVar();
            const sampled = sampleScalar(u, textcoord, opts.rgb);
            const newPx = (opts.mask ? fadeScalar(u, sampled, maskOpacity, opts) : sampled).toVar();

            If(maskOpacity.greaterThan(0.0).and(newPx.greaterThan(px)), () => {
                px.assign(newPx);
                maxTextcoord.assign(textcoord);
            });

            If(px.greaterThanEqual(top), () => {
                stop();
            });
        };

        if (u.field) {
            const { empty } = u.field.nodes;
            // a cell without a chunk holds the fill value throughout: one candidate for the maximum,
            // unless a plane or a mask cuts the cell and the value can still win
            const uncut = opts.mask ? TSL.bool(false).toVar() : clip.count.equal(int(0)).toVar();
            const best = (opts.mask ? max(empty, fadeScalar(u, empty, 0.0, opts)) : empty).toVar();

            marchChunks(u.field, {
                textcoord,
                first: textcoord.add(delta).toVar(),
                delta,
                count: sampleCount,
                skipEmpty: () => uncut.or(best.lessThanEqual(px)),
            }, sampleAt, () => {
                If(empty.greaterThan(px).and(uncut), () => {
                    px.assign(empty);
                    maxTextcoord.assign(textcoord);
                });
            });
        } else {
            Loop({
                start: 0, end: sampleCount, type: 'int', condition: '<',
            }, () => {
                textcoord.addAssign(delta);
                sampleAt(() => Break());
            });
        }

        const scaledPx = (opts.rgb ? px : scaleToRange(px, u.low, u.high)).toVar();

        // no sample at all leaves the start value, which a reversed range would map above 0
        If(scaledPx.greaterThan(0.0).and(px.greaterThan(NO_DATA)), () => {
            scaledPx.assign(min(scaledPx, 0.99));

            const ramp = u.colormap.sample(vec2(scaledPx, 0.5)).level(0);

            // RGB: the colour of the voxel that won the maximum, alpha out of the ramp
            pxColor.assign(opts.rgb ? vec4(u.volume.sample(maxTextcoord).level(0).rgb, ramp.a) : ramp);
        });

        if (aoPass) {
            const found = pxColor.a.greaterThanEqual(0.5).toVar();

            If(found, () => {
                outDepth.assign(modelViewMatrix.mul(vec4(maxTextcoord.sub(0.5), 1.0)).z);
            });

            return vec2(TSL.select(found, 1.0, 0.0), outDepth);
        }

        const normal = lightSpaces(u, volumeNormal(u, px, maxTextcoord, { ...opts, central: true }));
        const irradiance = lights.ambient.add(envIrradianceAt(lights, normal.world));
        const added = irradiance.mul(RECIPROCAL_PI).toVar();
        const specular = vec3(0.0).toVar();
        const f0 = mix(vec3(0.04), pxColor.rgb, u.metalness).toVar();
        const rough = max(u.roughness, 0.0525).toVar();
        const viewDir = lightSpaces(u, ray.direction.negate());

        sumLights(lights, normal, viewDir, (dir, color, n, v) => {
            const intensity = clamp(dot(dir, n), 0.0, 1.0).toVar();

            added.addAssign(color.mul(intensity.mul(0.95).add(0.05)));
            specular.addAssign(color.mul(intensity).mul(brdfGGX(dir, v, n, f0, 1.0, rough)).mul(pxColor.a));
        });

        return vec4(pxColor.rgb.mul(added).add(specular), pxColor.a);
    });

    return { march };
}

// what both marchers share as materials: back faces, no box clipping, composited by blending
function marchMaterial(fragment, aoPass) {
    const material = new THREE.NodeMaterial();

    material.fragmentNode = fragment;
    material.side = THREE.BackSide;
    // the box is never cut - the planes cut the samples (createClipPlanes)
    material.setupClipping = () => null;
    material.setupHardwareClipping = () => {};
    material.userData.k3dCustomShader = true;

    if (aoPass) {
        material.depthTest = true;
        material.depthWrite = true;
        material.blending = THREE.NoBlending;
    } else {
        material.depthTest = false;
        material.depthWrite = false;
        material.transparent = true;
    }

    return material;
}

/**
 * The AO prepass shell of a marcher: view z and marker 2 in the colour, the renderer's depth
 * encoding in the depth. No crossing: (almost) the far plane, still marked volumetric.
 */
function aoShellFragment(march, depthFromViewZ) {
    return Fn(() => {
        const hit = march().toVar();
        const found = hit.x.greaterThan(0.5);
        const outDepth = hit.y;
        const color = vec4(TSL.cameraFar.negate().mul(0.999999), 2.0, 0.0, 1.0).toVar();

        // through the renderer's encoding: a raw 0.999999 is the near plane of a reversed buffer
        TSL.depth.assign(depthFromViewZ(TSL.cameraFar.negate().mul(0.999999)));

        If(found, () => {
            color.assign(vec4(outDepth, 2.0, 0.0, 1.0));
            TSL.depth.assign(depthFromViewZ(outDepth));
        });

        return color;
    })();
}

/**
 * The light map pass (Volume.lightmap.fragment.glsl): transmittance towards the light, one
 * slice of the volume per tile of the target.
 */
function createLightMapMaterial(u, clip, opts) {
    const lightDirection = uniform(new THREE.Vector3());
    const material = new THREE.NodeMaterial();

    material.vertexNode = cameraProjectionMatrix.mul(vec4(TSL.positionGeometry, 1.0));
    material.fragmentNode = Fn(() => {
        const vUv = TSL.uv();
        const sliceCount = u.lightMapRenderTargetSize.div(u.lightMapSize.xy).toVar();
        const zidx = floor(vUv.x.mul(u.lightMapRenderTargetSize.x).div(u.lightMapSize.x))
            .add(floor(vUv.y.mul(u.lightMapRenderTargetSize.y).div(u.lightMapSize.y)).mul(sliceCount.x)).toVar();

        If(zidx.greaterThan(u.lightMapSize.z), () => {
            TSL.Discard();
        });

        const local = vec3(
            mod(vUv.x.mul(u.lightMapRenderTargetSize.x), u.lightMapSize.x).div(u.lightMapSize.x),
            mod(vUv.y.mul(u.lightMapRenderTargetSize.y), u.lightMapSize.y).div(u.lightMapSize.y),
            zidx.div(u.lightMapSize.z),
        ).toVar();

        // inside, one texel in from every face
        const deltaStep = vec3(1.0).div(u.lightMapSize);
        const s = TSL.step(deltaStep, local).sub(TSL.step(vec3(1.0).sub(deltaStep), local));

        If(s.x.mul(s.y).mul(s.z).lessThan(1.0), () => {
            TSL.Discard();
        });

        const reducedSamples = u.samples.div(2.0);
        const aabbMin = vec3(-0.5).mul(TSL.abs(u.scale));
        const aabbMax = vec3(0.5).mul(TSL.abs(u.scale));
        const box = intersectBox(local.sub(0.5).mul(u.scale), lightDirection.negate(), aabbMin, aabbMax);
        const backoff = length(u.scale.div(u.volumeMapSize)).toVar();
        const dist = select(box.tmin.greaterThanEqual(box.tmax), float(0.0), TSL.abs(box.tmax)).add(backoff).toVar();

        backoff.mulAssign(3.0);

        If(dist.lessThanEqual(backoff), () => {
            TSL.Discard();
        });

        const start = local.sub(lightDirection.mul(dist).div(u.scale));
        const end = local.sub(lightDirection.mul(backoff).div(u.scale));
        const delta = end.sub(start).toVar();
        const sampleCount = min(int(length(delta).mul(reducedSamples)), int(reducedSamples.mul(1.8))).toVar();

        delta.divAssign(float(sampleCount));

        const textcoord = start.sub(delta).toVar();
        const deltaStep2 = length(delta).toVar();
        const sumDensity = float(0.0).toVar();

        Loop({
            start: 0, end: sampleCount, type: 'int', condition: '<',
        }, () => {
            textcoord.addAssign(delta);

            If(clip.isClipped(textcoord.sub(0.5)), () => {
                Continue();
            });

            const px = sampleScalar(u, textcoord, opts.rgb).toVar();
            const scaledPx = (opts.rgb ? px : scaleToRange(px, u.low, u.high)).toVar();

            If(scaledPx.greaterThan(0.0).and(px.greaterThan(NO_DATA)), () => {
                scaledPx.assign(min(scaledPx, 0.99));

                const alpha = u.colormap.sample(vec2(scaledPx, 0.5)).level(0).a;
                const density = float(1.0).sub(pow(float(1.0).sub(alpha), deltaStep2.mul(u.alphaCoef)))
                    .mul(float(1.0).sub(sumDensity)).toVar();

                if (opts.mask) {
                    density.mulAssign(maskOpacityAt(u, textcoord));
                }

                sumDensity.addAssign(density);

                If(sumDensity.greaterThanEqual(0.99), () => {
                    sumDensity.assign(1.0);
                    Break();
                });
            });
        });

        return vec4(sumDensity, 0.0, 0.0, 1.0);
    })();
    material.depthTest = false;
    material.depthWrite = false;
    material.setupClipping = () => null;
    material.setupHardwareClipping = () => {};

    return { material, lightDirection };
}

module.exports = {
    MAX_CLIP_PLANES,
    emptyShadow,
    createVolumePeelNodes,
    createClipPlanes,
    createVolumeUniforms,
    uniformsContract,
    createVolumeMarch,
    createMIPMarch,
    createLightMapMaterial,
    marchMaterial,
    aoShellFragment,
    isNaNValue,
};
