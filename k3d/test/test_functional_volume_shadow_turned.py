"""The shadow map of a volume under a rotated model matrix.

No reference image: the unturned scene is the reference for the turned one.
"""
import numpy as np

import k3d

from .live_edit import image, js
from .test_functional_field_box import _turn
from .test_functional_field_light import BOX, KIND, _grid, _see


def test_a_turned_volume_casts_its_shadow_the_same_way():
    """The whole scene - volume, light and camera - turned about the origin is the same picture."""
    z, y, x = _grid((32, 32, 32), BOX)
    plate_and_block = ((z < -0.6) | ((np.abs(x) < 0.3) & (np.abs(y) < 0.3) & (np.abs(z + 0.05) < 0.12)))
    light = [0.7, 0, -1]
    shaded = []

    for turn in (np.eye(4), _turn([0.71, 0.71, 0], 60)):
        pictures = []

        for shadow in ("off", "on_demand"):
            obj = k3d.volume(plate_and_block.astype(np.float32), shadow=shadow, shadow_res=64,
                             **{**KIND["volume"], "alpha_coef": 300})
            obj.model_matrix = (turn @ np.diag([2, 2, 2, 1])).astype(np.float32)
            eye, up = turn[:3, :3] @ [3, 0, 3.2], turn[:3, :3] @ [0, 0, 1]
            _see(obj, camera=[*eye, 0, 0, 0, *up], screenshot_scale=0.35)

            js("""var o = K3DInstance.getWorld().K3DObjects.children[0];
                  if (o.refreshLightMap) { o.refreshLightMap(arguments[0]); }""", list(turn[:3, :3] @ light))
            pictures.append(image())

        shaded.append((pictures[0] - pictures[1]).sum(axis=2) > 40)

    assert shaded[0].sum() > 300
    assert (shaded[0] ^ shaded[1]).sum() < 0.1 * shaded[0].sum()
