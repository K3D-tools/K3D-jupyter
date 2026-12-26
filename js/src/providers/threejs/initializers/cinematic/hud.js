/**
 * The line of status in the corner of a cinematic plot: samples, the BVH build, the compile.
 * @param {Object} K3D current K3D instance
 * @param {Object} backend the path tracer backend, asked whether its kernels are compiling
 */
module.exports = function createHud(K3D, backend) {
    let hud = null;
    let hudText = null;

    function ensureHud() {
        if (hud !== null) {
            return hud;
        }

        hud = document.createElement('div');
        hud.style.cssText = 'position:absolute;top:0;left:0;padding:3px 6px;'
            + 'background:rgba(0,0,0,0.65);color:#eee;font:12px monospace;'
            + 'z-index:10;pointer-events:none;display:none;';
        K3D.getWorld().targetDOMNode.appendChild(hud);

        return hud;
    }

    // whole samples every pixel has, or the compile that holds the counter at zero
    function sampleHud(samples, budget) {
        // the counter cannot move until the kernels compile: say so rather than look stopped
        if (backend.isReady() && backend.isCompiling()) {
            return 'cinematic: compiling shader…';
        }

        const whole = Math.floor(Math.min(samples, budget));

        return `cinematic: ${whole} / ${budget} samples`;
    }

    function setHud(text) {
        const node = ensureHud();

        if (text === null) {
            node.style.display = 'none';
            hudText = null;

            return;
        }

        // the counter is touched once per tile; rewriting the same string flickers
        if (text !== hudText) {
            node.textContent = text;
            hudText = text;
        }

        node.style.display = 'block';
    }

    function hideHud() {
        if (hud !== null) {
            hud.style.display = 'none';
        }
    }

    return { setHud, sampleHud, hideHud };
};
