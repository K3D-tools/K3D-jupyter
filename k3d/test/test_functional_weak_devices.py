"""GPUs without the optional features of WebGPU, and a frame that throws."""
import numpy as np
import pytest

import k3d
from k3d.headless import get_headless_driver, k3d_remote

HIDE = """
const all = Object.getOwnPropertyDescriptor(GPUAdapter.prototype, 'features');
Object.defineProperty(GPUAdapter.prototype, 'features', {
    get() { return new Set([...all.get.call(this)].filter((name) => name !== '%s')); },
});
"""

X, Y, Z = np.meshgrid(*[np.linspace(-1, 1, 20)] * 3, indexing="ij")
BALL = np.clip(1.2 - np.sqrt(X * X + Y * Y + Z * Z), 0, 1).astype(np.float32)
LOOK = {"color_map": k3d.matplotlib_color_maps.Viridis}
FLAT = np.array([[-0.5, -0.5, 0], [0.5, -0.5, 0], [0.5, 0.5, 0], [-0.5, 0.5, 0]], np.float32)

SCENES = {
    "volume": lambda s: k3d.volume(BALL * s, color_range=[0, s], **LOOK),
    "mip": lambda s: k3d.mip(BALL * s, color_range=[0, s], **LOOK),
    "slice": lambda s: k3d.volume_slice(BALL * s, color_range=[0, s], slice_z=10, **LOOK),
    "mesh": lambda s: k3d.mesh(FLAT, [[0, 1, 2], [0, 2, 3]], volume=BALL * s, volume_bounds=[-0.5, 0.5] * 3,
                               color_range=[0, s], side="double", **LOOK),
    "texture": lambda s: k3d.texture(attribute=BALL[10] * s, color_range=[0, s], **LOOK),
}


def session(hidden=None, backend="webgpu"):
    plot = k3d.plot(grid_visible=False, camera_auto_fit=False, axes_helper=0, screenshot_scale=1,
                    colorbar_object_id=0, backend=backend)
    plot.camera = [1, -1.2, 1.2, 0, 0, 0, 0, 0, 1]
    driver = get_headless_driver()

    if hidden:
        driver.execute_cdp_cmd("Page.addScriptToEvaluateOnNewDocument", {"source": HIDE % hidden})

    return k3d_remote(plot, driver, width=200, height=150, port=0)


def picture(remote, *objects):
    plot = remote.k3d_plot

    for old in list(plot.objects):
        plot -= old

    for new in objects:
        plot += new

    remote.sync(hold_until_refreshed=True)

    return remote.browser.execute_async_script("""
        const done = arguments[0];
        window.randomMul = 0;
        K3DInstance.getScreenshot(1, true).then((canvas) => {
            const { width, height } = canvas;
            done([...canvas.getContext('2d').getImageData(0, 0, width, height).data]);
        }, (e) => done(String(e)));
    """)


@pytest.fixture(scope="module")
def full():
    remote = session()
    yield remote
    remote.close()


@pytest.mark.parametrize("hidden", ["float32-filterable", "float32-blendable", "depth32float-stencil8"])
def test_a_device_without_an_optional_feature_draws_the_same(full, hidden):
    remote = session(hidden)

    try:
        wrong = {}

        for name, scene in SCENES.items():
            # 1e6 is beyond a half float, 1e-6 below what it holds with any precision
            for scale in (1.0, 1e6, 1e-6):
                expected = np.array(picture(full, scene(scale)), int)
                drawn = np.array(picture(remote, scene(scale)), int)
                assert (expected[3::4] > 0).sum() > 500, (name, scale)

                if np.abs(expected - drawn).max() > 3:
                    wrong[name, scale] = int((np.abs(expected - drawn) > 3).sum()), int(np.abs(expected - drawn).max())

        assert hidden not in remote.browser.execute_script("return K3DInstance.gpuInfo.features")
        assert wrong == {}
    finally:
        remote.close()


def test_a_frame_that_throws_does_not_stop_the_next(full):
    before = picture(full, SCENES["mesh"](1.0))

    failure = full.browser.execute_async_script("""
        const done = arguments[0];
        const { renderer } = K3DInstance.getWorld();
        const draw = renderer.render;

        renderer.render = function (scene, ...rest) {
            if (scene === K3DInstance.getScene()) {
                renderer.render = draw;
                throw new Error('one bad draw');
            }

            return draw.call(this, scene, ...rest);
        };
        setTimeout(() => done('no answer'), 5000);
        K3DInstance.getWorld().render(true).then(() => done('drawn'), (e) => done(e.message));
    """)

    assert failure == "one bad draw"
    assert picture(full, SCENES["mesh"](1.0)) == before


def test_cinematic_without_webgpu_says_so_once_and_for_good():
    remote = session(backend="webgl2")

    try:
        picture(remote, SCENES["mesh"](1.0))
        # as a snapshot saved in cinematic opens: there is no earlier mode to stay in
        answer, banners = remote.browser.execute_async_script("""
            const done = arguments[0];
            const world = K3DInstance.getWorld();

            K3DInstance.parameters.renderer = 'cinematic';
            Promise.all([1, 2, 3].map(() => world.render(true)))
                .then(() => K3DInstance.getScreenshot(1, true))
                .then(() => 'a picture', (e) => e.message)
                .then((answer) => setTimeout(() => done([
                    answer, document.querySelectorAll('#K3D-error-console li').length,
                ]), 6000));
        """)
    finally:
        remote.close()

    assert "cannot start" in answer
    assert banners == 1
