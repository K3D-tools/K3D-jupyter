// Lighting for K3D's own materials (point impostors, ray marchers): the simple renderer's light kit
// and the environment's SH digest as uniforms, and three's GLSL BRDFs ported 1:1.
const THREE = require('three');

const {
    Fn, If, float, int, vec3, uniform, uniformArray, sqrt, max, exp2, normalize, dot, clamp, renderGroup,
} = THREE.TSL;

const RECIPROCAL_PI = 0.3183098861837907;
const EPSILON = 1e-6;
// the kit's four, and room for the plot's own lights as these shaders take them (lighting.js)
const MAX_DIR_LIGHTS = 8;
let warned = false;

function createLightNodes(world) {
    const directions = [];
    const colors = [];

    for (let i = 0; i < MAX_DIR_LIGHTS; i++) {
        directions.push(new THREE.Vector3(0, 0, 1));
        colors.push(new THREE.Vector3(0, 0, 0));
    }

    // one buffer a render, not one an object: an array in the object group is uploaded for every object drawn
    const shared = (node) => node.setGroup(renderGroup);
    const nodes = {
        ambient: shared(uniform(new THREE.Vector3(0, 0, 0))),
        dirCount: shared(uniform(0, 'int')),
        // view space: the kit rides on the camera, so a light's direction is its own position
        dirDirections: shared(uniformArray(directions, 'vec3')),
        dirColors: shared(uniformArray(colors, 'vec3')),
        // shared by reference with the world's environment uniforms
        envSH: shared(uniformArray(world.k3dEnvSH.value, 'vec3')),
        envRotation: shared(uniform(world.k3dEnvRotation.value)),
        envLightDir: shared(uniform(world.k3dEnvLightDir.value)),
        envLightColor: shared(uniform(world.k3dEnvLightColor.value)),
        envSurfaceBoost: shared(uniform(world.k3dEnvSurfaceBoost.value)),
        // 0 while the environment is dark, as in simple: its terms are skipped, not summed as zeros
        envOn: shared(uniform(0, 'int')),
    };

    // what three's WebGL light uniforms held: visible directional lights in scene order, then
    // `extra` - { direction (view space, towards the light), color (irradiance) } - for the
    // plot's own lights
    nodes.refresh = function (ambientLights, directionalLights, extra = []) {
        const ambient = nodes.ambient.value.set(0, 0, 0);

        ambientLights.forEach((light) => {
            if (light.visible) {
                ambient.x += light.color.r * light.intensity;
                ambient.y += light.color.g * light.intensity;
                ambient.z += light.color.b * light.intensity;
            }
        });

        let count = 0;

        directionalLights.forEach((light) => {
            if (!light.visible || count >= MAX_DIR_LIGHTS) {
                return;
            }

            directions[count].copy(light.position).sub(light.target.position).normalize();
            colors[count].set(light.color.r, light.color.g, light.color.b).multiplyScalar(light.intensity);
            count++;
        });

        extra.forEach((light) => {
            if (count >= MAX_DIR_LIGHTS) {
                if (!warned) {
                    console.warn(`K3D: points and volumes take ${MAX_DIR_LIGHTS} lights at once, the rest is left out`);
                    warned = true;
                }

                return;
            }

            directions[count].copy(light.direction);
            colors[count].copy(light.color);
            count++;
        });

        nodes.dirCount.value = count;
        nodes.envSurfaceBoost.value = world.k3dEnvSurfaceBoost.value;
        nodes.envOn.value = (world.k3dEnvLightColor.value.lengthSq() > 0.0
            || world.k3dEnvSH.value.some((band) => band.lengthSq() > 0.0)) ? 1 : 0;
    };

    return nodes;
}

const brdfLambert = (diffuseColor) => diffuseColor.mul(RECIPROCAL_PI);

const fSchlick = (f0, f90, dotVH) => {
    const fresnel = exp2(dotVH.mul(-5.55473).sub(6.98316).mul(dotVH));

    return f0.mul(float(1.0).sub(fresnel)).add(float(f90).mul(fresnel));
};

const vGGXSmithCorrelated = (alpha, dotNL, dotNV) => {
    const a2 = alpha.mul(alpha);
    const gv = dotNL.mul(sqrt(a2.add(float(1.0).sub(a2).mul(dotNV.mul(dotNV)))));
    const gl = dotNV.mul(sqrt(a2.add(float(1.0).sub(a2).mul(dotNL.mul(dotNL)))));

    return float(0.5).div(max(gv.add(gl), EPSILON));
};

const dGGX = (alpha, dotNH) => {
    const a2 = alpha.mul(alpha);
    const denom = dotNH.mul(dotNH).mul(a2.sub(1.0)).add(1.0);

    return a2.mul(RECIPROCAL_PI).div(denom.mul(denom));
};

// three's BRDF_GGX without anisotropy and iridescence
const brdfGGX = Fn(([lightDir, viewDir, normal, f0, f90, roughness]) => {
    const alpha = roughness.mul(roughness);
    const halfDir = normalize(lightDir.add(viewDir));
    const dotNL = clamp(dot(normal, lightDir), 0.0, 1.0);
    const dotNV = clamp(dot(normal, viewDir), 0.0, 1.0);
    const dotNH = clamp(dot(normal, halfDir), 0.0, 1.0);
    const dotVH = clamp(dot(viewDir, halfDir), 0.0, 1.0);
    const F = fSchlick(f0, f90, dotVH);
    const V = vGGXSmithCorrelated(alpha, dotNL, dotNV);
    const D = dGGX(alpha, dotNH);

    return F.mul(V.mul(D));
});

// three's shGetIrradianceAt, with the coefficients as a uniform array
const shIrradianceAt = (normal, sh) => {
    const x = normal.x;
    const y = normal.y;
    const z = normal.z;
    const c = (i) => sh.element(int(i));

    return c(0).mul(0.886227)
        .add(c(1).mul(2.0 * 0.511664).mul(y))
        .add(c(2).mul(2.0 * 0.511664).mul(z))
        .add(c(3).mul(2.0 * 0.511664).mul(x))
        .add(c(4).mul(2.0 * 0.429043).mul(x).mul(y))
        .add(c(5).mul(2.0 * 0.429043).mul(y).mul(z))
        .add(c(6).mul(z.mul(z).mul(0.743125).sub(0.247708)))
        .add(c(7).mul(2.0 * 0.429043).mul(x).mul(z))
        .add(c(8).mul(0.429043).mul(x.mul(x).sub(y.mul(y))));
};

// the environment's irradiance at a normal held in a var; inside a Fn
const envIrradianceAt = (lights, normal) => {
    const irradiance = vec3(0.0).toVar();

    If(lights.envOn.equal(int(1)), () => {
        irradiance.assign(shIrradianceAt(lights.envRotation.mul(normal), lights.envSH));
    });

    return irradiance;
};

module.exports = {
    MAX_DIR_LIGHTS,
    createLightNodes,
    brdfLambert,
    brdfGGX,
    shIrradianceAt,
    envIrradianceAt,
};
