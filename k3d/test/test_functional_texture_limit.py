"""A volume with an axis longer than the 3D textures of the GPU."""
import numpy as np
import pytest

import k3d

from .live_edit import differing, ink, js, shot

BOX = [-1, 1, -1, 1, -1, 1]


@pytest.mark.parametrize("kind", ["volume", "mip", "volume_slice"])
def test_a_volume_longer_than_the_gpu_takes_costs_only_itself(kind):
    most = js("return K3DInstance.gpuInfo.maxTexture3DSize")

    if most > 4096:
        pytest.skip("such an array is too large for a test")

    def marker():
        return k3d.mesh([[0, 0, 0], [1, 0, 0], [0, 0, 1]], [[0, 1, 2]], side="double")

    alone = shot(marker(), screenshot_scale=0.5)
    volume = getattr(k3d, kind)(np.ones((2, 2, most + 1), np.float32), color_range=[0, 1], bounds=BOX)
    both = shot(marker(), volume, screenshot_scale=0.5)

    assert ink(alone) > 500
    assert differing(alone, both) == 0
    assert "does not fit this GPU" in js("return document.body.textContent")
