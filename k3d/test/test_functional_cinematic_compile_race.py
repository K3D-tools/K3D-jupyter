"""A scene handed to the tracer while its kernel is being built does not break the kernel.

The build used to be spread over several turns: an edit in the first moments of a cinematic plot
landed between two of them, and cinematic then failed until the page was reloaded.
"""

from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import k3d

from .plot_compare import prepare


def test_a_scene_set_during_the_kernel_build():
    prepare()
    vertices = np.array([[-1, 0, -1], [1, 0, -1], [0, 0, 1]], np.float32)
    mesh = k3d.mesh(vertices, np.array([[0, 1, 2]], np.uint32), color=0x203040, side="double")
    pytest.plot += mesh
    pytest.plot.camera = [0, -4, 0, 0, 0, 0, 0, 0, 1]
    pytest.headless.sync(hold_until_refreshed=True)
    browser = pytest.headless.browser

    browser.execute_script("""
        const { renderer } = K3DInstance.getWorld();
        const compile = renderer.compileComputeAsync;
        window.__handovers = 0;
        window.__restore = () => { renderer.compileComputeAsync = compile; };
        renderer.compileComputeAsync = function (...args) {
            const built = compile.apply(this, args);
            const tracer = window.__k3dTracer;
            if (window.__handovers < 1) {
                window.__handovers += 1;
                setTimeout(() => tracer.setScene(tracer.scene, tracer.camera), 0);
            }
            return built;
        };""")

    pytest.plot.renderer = "cinematic"
    pytest.plot.cinematic_samples = 4
    pytest.plot.screenshot_scale = 0.25
    try:
        pytest.headless.sync(hold_until_refreshed=True)
        pytest.headless.get_screenshot(True)

        # the handover above skipped K3D's own preparation: an ordinary edit is what has to work
        mesh.vertices = vertices * 1.1
        pytest.headless.sync(hold_until_refreshed=True)
        image = np.asarray(Image.open(BytesIO(pytest.headless.get_screenshot(True))).convert("RGB"))
    finally:
        browser.execute_script("window.__restore()")
        pytest.plot.screenshot_scale = 1.0
        pytest.plot.renderer = "simple"

    assert browser.execute_script("return window.__handovers") > 0
    assert (image.min(axis=2) < 200).mean() > 0.02
