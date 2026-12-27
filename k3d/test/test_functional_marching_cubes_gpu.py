"""Marching cubes on the GPU gives the mesh the CPU kernel gives.

One field is polygonised by both in one page and the positions compared vertex by vertex: as many,
in the same order, a float32 rounding apart at most.
"""
import numpy as np
import pytest

import k3d

from .plot_compare import prepare

SETTINGS = "K3DInstance.Provider.Objects.MarchingCubes.settings"

# compute dispatches are counted: a GPU run that fell back would compare the CPU kernel with itself
WATCH = """
const renderer = K3DInstance.getWorld().renderer;

window.__march = {computes: 0, compute: renderer.compute, threshold: %(settings)s.gpuMinCells};
renderer.compute = function () {
    window.__march.computes += 1;

    return window.__march.compute.apply(renderer, arguments);
};
%(settings)s.gpuMinCells = Infinity;
""" % {"settings": SETTINGS}

KEEP = """
const mesh = K3DInstance.getWorld().K3DObjects.children[0];

window.__march.cpu = mesh.geometry.attributes.position.array.slice();
window.__march.cpuComputes = window.__march.computes;
%(settings)s.gpuMinCells = 0;
""" % {"settings": SETTINGS}

COMPARE = """
const mesh = K3DInstance.getWorld().K3DObjects.children[0];
const gpu = mesh.geometry.attributes.position.array;
const cpu = window.__march.cpu;
let worst = 0;
let differing = 0;

for (let i = 0; i < Math.min(cpu.length, gpu.length); i++) {
    const d = Math.abs(cpu[i] - gpu[i]);

    if (!(d <= worst)) {
        worst = d;
    }

    if (cpu[i] !== gpu[i]) {
        differing += 1;
    }
}

return {
    cpu: cpu.length, gpu: gpu.length, worst: worst, differing: differing,
    cpuComputes: window.__march.cpuComputes, computes: window.__march.computes,
    indexed: mesh.geometry.index !== null,
};
"""

RESTORE = """
if (window.__march) {
    K3DInstance.getWorld().renderer.compute = window.__march.compute;
    %(settings)s.gpuMinCells = window.__march.threshold;
    delete window.__march;
}
""" % {"settings": SETTINGS}


def _field(shape=(36, 44, 52)):
    """Lumps of several sizes, so most of the 256 cases turn up, and nothing symmetric."""
    z, y, x = np.mgrid[0:shape[0], 0:shape[1], 0:shape[2]].astype(np.float32)
    field = (np.sin(x * 0.31) * np.cos(y * 0.23) + np.sin(z * 0.41 + x * 0.07) * 0.8
             + np.cos((x + y + z) * 0.11) * 0.5)

    return field.astype(np.float32)


def _both(build):
    """The comparison of one object made on the CPU and then on the GPU."""
    if (pytest.headless.get_gpu_info() or {}).get("backend") != "webgpu":
        pytest.skip("the GPU kernel needs the WebGPU backend")

    prepare()
    script = pytest.headless.browser.execute_script

    try:
        script(WATCH)

        on_cpu = build()
        pytest.plot += on_cpu
        pytest.headless.sync(hold_until_refreshed=True)
        script(KEEP)
        pytest.plot -= on_cpu
        pytest.headless.sync(hold_until_refreshed=True)

        pytest.plot += build()
        pytest.headless.sync(hold_until_refreshed=True)

        return script(COMPARE)
    finally:
        script(RESTORE)


def _assert_same_mesh(result, tolerance):
    assert result["cpuComputes"] == 0, "the CPU run dispatched compute work"
    assert result["computes"] == 2, f"expected a count pass and an emit pass, got {result}"
    assert result["cpu"] > 9000, f"the field should give a real mesh, got {result}"
    assert result["gpu"] == result["cpu"], result
    assert result["worst"] <= tolerance, result


def test_gpu_kernel_gives_the_cpu_mesh():
    field = _field()
    result = _both(lambda: k3d.marching_cubes(field, level=0.2))

    # coordinates run over 0..1: a few units in the last place of a float32
    _assert_same_mesh(result, 4e-7)


def test_gpu_kernel_cuts_on_the_float64_level():
    field = _field()
    # voxels exactly on the float32 nearest to the level, which lies below the level itself
    field[::3, ::2, ::5] = np.float32(0.7)
    assert float(np.float32(0.7)) < 0.7

    result = _both(lambda: k3d.marching_cubes(field, level=0.7))

    _assert_same_mesh(result, 4e-7)


def test_gpu_kernel_with_spacings():
    field = _field()
    spacings = [np.linspace(0.5, 2.0, n - 1).astype(np.float32) for n in field.shape[::-1]]
    result = _both(lambda: k3d.marching_cubes(
        field, level=0.2, spacings_x=spacings[0], spacings_y=spacings[1], spacings_z=spacings[2]))

    # coordinates run over the summed spacings here, tens of units
    _assert_same_mesh(result, 4e-5)


def test_gpu_kernel_feeds_smooth_shading():
    field = _field()
    result = _both(lambda: k3d.marching_cubes(field, level=0.2, flat_shading=False))

    # merged for the normals: the vertices met in the same order, or the two would not line up
    assert result["indexed"]
    assert result["computes"] == 2, result
    assert result["gpu"] == result["cpu"], result
    assert result["worst"] <= 4e-7, result


def test_gpu_kernel_with_nothing_to_draw():
    field = _field()
    result = _both(lambda: k3d.marching_cubes(field, level=100.0))

    # the count pass finds no vertex and the emit pass never runs
    assert result["computes"] == 1, result
    assert result["cpu"] == 0 and result["gpu"] == 0, result
