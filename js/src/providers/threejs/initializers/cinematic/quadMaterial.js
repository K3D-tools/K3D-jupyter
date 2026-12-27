const THREE = require('three');

// a full-screen pass: no depth, and either one blend equation or none
function quadMaterial(fragment, blending) {
    const material = new THREE.NodeMaterial();

    material.fragmentNode = fragment;
    material.depthTest = false;
    material.depthWrite = false;
    material.premultipliedAlpha = false;

    if (blending) {
        material.transparent = true;
        material.blending = THREE.CustomBlending;
        material.blendEquation = THREE.AddEquation;
        material.blendEquationAlpha = THREE.AddEquation;
        Object.assign(material, blending);
    } else {
        material.blending = THREE.NoBlending;
    }

    return material;
}

module.exports = quadMaterial;
