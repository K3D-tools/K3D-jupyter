"""Voxel outlines keep the plot's size when it is resized while the voxels are being meshed.

The chunks are meshed in slices, so a notebook laying itself out can resize the plot in between.
The outline width is worked out from the plot's size; a stale one draws them thick enough to
paint the voxels black.
"""
import numpy as np
import pytest

import k3d

from .plot_compare import prepare

RESIZE_WHILE_LOADING = """
const done = arguments[arguments.length - 1];
const world = K3DInstance.getWorld();
const id = Object.keys(world.ObjectsListJson)[0];
const target = world.targetDOMNode;
const { width } = target.style;
const outlines = () => {
    const sizes = [];

    world.ObjectsById[id].traverse((node) => {
        if (node.material && node.material.userData.outline) {
            sizes.push(node.material.uniforms.resolution.value.x);
        }
    });

    return sizes;
};
let step = 0;
let loading = true;

// a new width every few milliseconds, so the last one always lands before the voxels do
const resize = () => {
    if (loading) {
        step += 1;
        target.style.width = `${600 - step}px`;
        K3DInstance.resizeHelper();
        setTimeout(resize, 1);
    }
};

const load = K3DInstance.reload(world.ObjectsListJson[id], null).then(() => {
    loading = false;
});

resize();
load.then(() => {
    const result = { steps: step, width: world.width, outlines: outlines() };

    target.style.width = width;
    K3DInstance.resizeHelper();
    done(result);
});
"""


@pytest.mark.parametrize("opacity", [1.0, 0.5], ids=["merged_outlines", "outlines_per_chunk"])
def test_outlines_follow_a_resize_during_meshing(opacity):
    prepare()

    # a strip of 100 chunks (96 voxels each): the meshing yields between every twenty
    voxels = np.zeros((1, 1, 96 * 100), np.uint8)
    voxels[..., ::16] = 1
    pytest.plot += k3d.voxels(voxels, outlines=True, opacity=opacity)
    pytest.headless.sync(hold_until_refreshed=True)
    pytest.headless.browser.set_script_timeout(60)

    result = pytest.headless.browser.execute_async_script(RESIZE_WHILE_LOADING)

    assert result["steps"] > 2
    assert result["outlines"]
    assert set(result["outlines"]) == {result["width"]}
