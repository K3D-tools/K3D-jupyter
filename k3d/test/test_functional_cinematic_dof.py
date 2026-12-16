"""Depth of field must cost nothing until it is asked for.

The cinematic renderer's camera is a PhysicalCamera so that the path tracer will read a lens off
it: the tracer's camera shim builds every ray through the camera's focal plane and offsets its
origin by a sample of the aperture. That class defaults to f/1.4, an aperture of a dozen scene
units or more, so the visual reference suite rests on the aperture staying shut (bokeh 0) while
cinematic_bokeh_size is 0 - and on the focal plane staying in front of the lens even then: at a
focus distance of 0 the plane is the eye and every ray turns back.

Read from the camera the shim reads rather than from pixels: those values are the invariant, and
a pixel comparison would only say that two images look the same at whatever sample count the
test can afford.
"""
import numpy as np
import pytest

import k3d

from .plot_compare import prepare

STATE = """
var t = window.__k3dTracer;
var c = window.K3DInstance.getWorld().camera;

return {
    dof: t.camera.bokehSize > 0 ? 1 : 0,
    uniformBokeh: t.camera.bokehSize,
    uniformFocus: t.camera.focusDistance,
    uniformBlades: t.camera.apertureBlades,
    cameraIsPhysical: typeof c.fStop !== 'undefined',
    tracerReadsWorldCamera: t.camera === c
};
"""

VERTICES = np.array([[-1, -1, 0], [1, -1, 0], [0, 1, 0]], dtype=np.float32)
INDICES = np.array([[0, 1, 2]], dtype=np.uint32)


def _render_and_read():
    pytest.headless.sync(hold_until_refreshed=True)
    pytest.headless.get_screenshot(True)

    return pytest.headless.browser.execute_script(STATE)


def test_depth_of_field_is_off_until_the_aperture_opens():
    prepare()
    plot = pytest.plot
    plot += k3d.mesh(VERTICES, INDICES, color=0x3F6BFA)
    plot.renderer = "cinematic"
    plot.cinematic_samples = 1

    closed = _render_and_read()
    assert closed["cameraIsPhysical"], (
        "the world camera is not a PhysicalCamera, so the tracer cannot read a lens off it at all")
    assert closed["dof"] == 0, (
        "the aperture is open (bokeh %s) with cinematic_bokeh_size 0, and every reference "
        "image in the suite is at its mercy" % closed["uniformBokeh"])
    assert closed["uniformBokeh"] == 0
    assert closed["tracerReadsWorldCamera"]
    assert closed["uniformFocus"] > 0.0, (
        "the focal plane of a pinhole is at %s: the shim aims every ray through it, so at 0 "
        "they all turn back and the image is the background alone" % closed["uniformFocus"])

    # the camera's own target, which is what a focus distance of 0 means
    plot.cinematic_bokeh_size = 0.5
    plot.cinematic_aperture_blades = 6
    opened = _render_and_read()

    assert opened["dof"] == 1, "the aperture opened and the tracer's camera did not follow"
    # the parameter is a diameter in scene units; the shader wants millimetres against metres
    assert opened["uniformBokeh"] == pytest.approx(500.0)
    assert opened["uniformBlades"] == 6
    assert opened["uniformFocus"] > 0.0, (
        "focus distance resolved to %s - with the parameter left at 0 it should follow the "
        "camera's target" % opened["uniformFocus"])

    # an iris of one or two sides is not a shape, and must read as a circle rather than as noise
    plot.cinematic_aperture_blades = 0
    assert _render_and_read()["uniformBlades"] == 0

    plot.cinematic_bokeh_size = 0.0
    back = _render_and_read()
    assert back["dof"] == 0, "closing the aperture did not reach the tracer's camera"
    assert back["uniformBokeh"] == 0


def test_the_compile_a_volume_plus_aperture_needs_is_not_read_as_a_stall():
    """The watchdog counts turns, and a compile spends them without advancing a sample.

    PathTracingRenderer.update() returns on _compilePromise and WebGLPathTracer.renderSample()
    gates on the same flag, so while a program links the sample counter sits at exactly 0 -
    which is what a stall looks like from outside. The ceiling was 5000 turns of a setTimeout
    the browser clamps to 4 ms, i.e. ~20 s, against ~16 s for the volume shader alone on a
    laptop 4070; opening the aperture makes FEATURE_DOF 1, which is a different program again,
    and the first render of a volume with a lens died on its own guard.

    This renders the combination that failed. It does not pin the timing - the compile here is
    whatever this machine's driver costs, and on a fast one the old code would have survived
    too - so read it as a guard on the combination, not as a reproduction of the ceiling.
    """
    prepare()
    plot = pytest.plot

    n = 24
    grid = (np.mgrid[0:n, 0:n, 0:n] + 0.5) / n - 0.5
    ball = np.where(np.sqrt((grid ** 2).sum(axis=0)) < 0.4, 1.0, 0.0).astype(np.float32)

    plot += k3d.volume(ball, color_range=[0.0, 1.0], alpha_coef=30.0,
                       bounds=[-0.5, 0.5, -0.5, 0.5, -0.5, 0.5])
    plot.renderer = "cinematic"
    plot.cinematic_samples = 1
    plot.cinematic_bokeh_size = 0.5

    state = _render_and_read()

    assert state["dof"] == 1, "the aperture is open and the volume shader did not get the lens"
    assert state["uniformBokeh"] == pytest.approx(500.0)
