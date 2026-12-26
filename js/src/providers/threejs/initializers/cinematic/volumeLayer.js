const THREE = require('three');
const { windowDepth } = require('../../helpers/nodes');

const { vec4, positionView } = THREE.TSL;

/**
 * The raster half of a cinematic frame: MIPs and volumes the tracer did not take over stay out
 * of the BVH. They march from the camera to the first traced hit (proxy-scene depth, through
 * the peel segment nodes) into a premultiplied layer the presenter composites over the
 * accumulation, before the tone curve.
 * @param {Object} K3D current K3D instance
 * @param {Object} self the world the Renderer initializer runs on
 */
module.exports = function createVolumeLayer(K3D, self) {
    const cinematicVolume = { depth: null, layer: null, active: false };

    // the proxy scene's window depth, what the segment bounds read
    const proxyDepthMaterial = new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide });

    proxyDepthMaterial.outputNode = vec4(windowDepth(positionView.z), 0.0, 0.0, 1.0);
    proxyDepthMaterial.blending = THREE.NoBlending;
    // an override inherits the object's `transparent`: no back-then-front pair for a depth
    proxyDepthMaterial.forceSinglePass = true;

    function ensureCinematicVolumeTargets(width, height) {
        if (cinematicVolume.depth !== null
            && cinematicVolume.depth.width === width
            && cinematicVolume.depth.height === height) {
            return;
        }

        if (cinematicVolume.depth !== null) {
            cinematicVolume.depth.dispose();
            cinematicVolume.layer.dispose();
        }

        cinematicVolume.depth = new THREE.RenderTarget(width, height, {
            minFilter: THREE.NearestFilter,
            magFilter: THREE.NearestFilter,
            format: THREE.RedFormat,
            type: THREE.FloatType,
        });
        cinematicVolume.layer = new THREE.RenderTarget(width, height, {
            minFilter: THREE.NearestFilter,
            magFilter: THREE.NearestFilter,
            type: THREE.HalfFloatType,
            depthBuffer: false,
        });
    }

    // marches volumes/MIPs into the layer target, cut at proxy-scene depth; once per accumulation
    function renderCinematicVolumeLayer(proxyScene, width, height) {
        const world = K3D.getWorld();
        const volumeObjects = [];
        // a volume the tracer tracks through is neither marched again nor a depth cut for the rest
        const traced = new Set();
        const tracedProxies = [];

        proxyScene.traverse((node) => {
            if (node.userData.k3dVolumeSource) {
                if (node.userData.k3dVolumeRejected !== true) {
                    traced.add(node.userData.k3dVolumeSource);
                }

                tracedProxies.push(node);
            }
        });

        world.K3DObjects.traverse((obj) => {
            if (obj.visible && obj.userData.k3dVolumeShell && !traced.has(obj)) {
                volumeObjects.push(obj);
            }
        });

        cinematicVolume.active = false;

        if (volumeObjects.length === 0) {
            return false;
        }

        ensureCinematicVolumeTargets(width, height);
        self.camera.updateMatrixWorld();

        // overrideMaterial does not cover scene.background: env colours in the depth read as surfaces
        const savedBackground = proxyScene.background;
        const peel = self.k3dVolumePeel;
        const shown = [];

        // the mutations below are global state the other renderers read - restore on throw
        try {
            proxyScene.background = null;
            tracedProxies.forEach((node) => {
                node.visible = false;
            });

            self.renderer.setRenderTarget(cinematicVolume.depth);
            self.renderer.setClearColor(0xffffff, 1);
            self.renderer.clear(true, true, false);
            proxyScene.overrideMaterial = proxyDepthMaterial;
            self.renderer.render(proxyScene, self.camera);

            peel.segment.value = 1;
            peel.nearTexture.value = null;
            peel.farTexture.value = cinematicVolume.depth.texture;
            peel.invProjection.value.copy(self.camera.projectionMatrixInverse);
            peel.invView.value.copy(self.camera.matrixWorld);

            // leaves only - hiding the K3DObjects group would hide the volumes too
            world.K3DObjects.traverse((obj) => {
                if (obj.visible && obj.material && (!obj.userData.k3dVolumeShell || traced.has(obj))) {
                    obj.visible = false;
                    shown.push(obj);
                }
            });

            self.renderer.setRenderTarget(cinematicVolume.layer);
            self.renderer.setClearColor(0, 0);
            self.renderer.clear(true, false, false);
            self.renderer.render(self.scene, self.camera);
        } finally {
            proxyScene.overrideMaterial = null;
            proxyScene.background = savedBackground;
            tracedProxies.forEach((node) => {
                node.visible = true;
            });
            shown.forEach((obj) => {
                obj.visible = true;
            });
            peel.segment.value = 0;
        }

        cinematicVolume.active = true;

        return true;
    }

    return { targets: cinematicVolume, render: renderCinematicVolumeLayer };
};
