// The physical material for a transmissive mesh. Three refracts what is already in the
// framebuffer and fades the glass out where that is empty; K3D's frame is cleared transparent
// and the background is the page behind it, so glass over nothing vanished. Here the empty
// part of the backdrop is the background colour and the glass keeps its own opacity.
/* eslint-disable max-classes-per-file */
const THREE = require('three');

const { PhysicalLightingModel } = THREE;
const {
    vec4, uniform, diffuseColor, diffuseContribution, attenuationColor, attenuationDistance, thickness,
} = THREE.TSL;

class GlassLightingModel extends PhysicalLightingModel {
    constructor(background, ...args) {
        super(...args);
        this.background = background;
    }

    start(builder) {
        if (!this.transmission) {
            super.start(builder);

            return;
        }

        // three scales the alpha by the backdrop's coverage; the material's own is kept
        const alpha = diffuseColor.a.toVar();

        super.start(builder);

        const { context } = builder;
        // the frame is premultiplied: the uncovered share of the sample is the background,
        // seen through the glass with its tint and Beer's law over the thickness
        const missing = context.backdrop.a.oneMinus().clamp();
        const attenuation = attenuationColor.max(1e-4).log().div(attenuationDistance).mul(thickness)
            .exp();
        const fill = this.background.mul(diffuseContribution.rgb).mul(attenuation).mul(missing);

        context.backdrop = vec4(context.backdrop.rgb.add(fill), 1.0);
        diffuseColor.a.assign(alpha);
    }
}

class GlassMaterial extends THREE.MeshPhysicalMaterial {
    constructor(K3D, parameters) {
        super(parameters);

        // the plot's clear colour, read when a frame renders so a change reaches the glass
        this.k3dBackground = uniform(new THREE.Color(0xffffff)).onRenderUpdate(() => {
            const { clearColor } = K3D.parameters;

            this.k3dBackground.value.set(clearColor >= 0 ? clearColor : 0xffffff);
        });
    }

    // the argument list of MeshPhysicalNodeMaterial.setupLightingModel, three r186
    setupLightingModel() {
        return new GlassLightingModel(
            this.k3dBackground,
            this.useClearcoat,
            this.useSheen,
            this.useIridescence,
            this.useAnisotropy,
            this.useTransmission,
            this.useDispersion,
            this.useRetroreflection,
        );
    }
}

module.exports = { GlassMaterial };
