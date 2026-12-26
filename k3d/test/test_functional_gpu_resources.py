"""What a plot replaces or removes leaves the GPU."""
import numpy as np

import k3d

VOLUME = np.random.default_rng(0).random((10, 11, 12), np.float32)
SLICE = {"color_map": k3d.matplotlib_color_maps.Viridis, "color_range": [0, 1]}


def triangle(**kwargs):
    return k3d.mesh(np.array([[-1, 0, -1], [1, 0, -1], [0, 0, 1]], np.float32), [[0, 1, 2]],
                    side="double", **kwargs)


def test_what_a_plot_replaces_leaves_the_gpu(bridge):
    memory = "var m = plot('view').getWorld().renderer.info.memory; return [m.textures, m.geometries]"
    masks = {"mask": (VOLUME > 0.5).astype(np.uint8), "active_masks": [1], "color_map_masks": [0, 0xFF0000]}
    cut = k3d.volume_slice(VOLUME, slice_z=5, **SLICE, **masks)
    plot = bridge.plot(triangle(), cut, renderer="advanced")
    plot.axes_helper = 1.0
    bridge.show(plot)

    def replace():
        for environment, renderer, colors, active in (
                ("studio", "simple", [1, 2, 3], [0]), ("neutral", "advanced", [4, 5, 6], [1])):
            plot.environment = environment
            plot.renderer = renderer
            plot.axes_helper_colors = colors
            cut.active_masks = active
            cut.color_map_masks = [0, 0xFF00 * len(active) + active[0]]
            bridge.image()

        cloud = k3d.points(np.eye(3, dtype=np.float32), point_size=0.1, attribute=[0, 0.5, 1], **SLICE)
        dense = k3d.volume(VOLUME, shadow="on_demand", **SLICE)
        for obj in (cloud, dense):
            plot.__iadd__(obj)
            bridge.image()
            plot.__isub__(obj)
            bridge.image()

    replace()
    after_one = bridge.js(memory)
    for _ in range(2):
        replace()

    assert bridge.js(memory) == after_one
