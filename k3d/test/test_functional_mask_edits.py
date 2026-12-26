"""A mask, its opacities or its colours given or cleared live draw what a fresh object draws."""
import numpy as np
import pytest

import k3d

from .live_edit import differing, image, ink, shot

AXIS = np.linspace(-1, 1, 12)
Z, Y, X = np.meshgrid(AXIS, AXIS, AXIS, indexing="ij")
FIELD = (1.2 - X * X - Y * Y * 0.5 - Z * Z).astype(np.float32)
MASK = ((X > 0) + 2 * (Y > 0)).astype(np.uint8)
LOOK = {"color_range": [-1.0, 1.2], "color_map": [0, 0, 0, 1, 0.5, 0, 1, 0, 1, 1, 0, 0],
        "bounds": [-1, 1, -1, 1, -1, 1]}
OPACITIES = [1, 0.3, 1, 0]
COLORS = [0xff, 0xff00, 0xff0000, 0xffff00]


def _check(create, start, edits):
    obj = create(FIELD, **LOOK, **start)
    before = shot(obj, screenshot_scale=0.35)

    for name, value in edits.items():
        setattr(obj, name, value)

    live = image()
    fresh = shot(create(FIELD, **LOOK, **{**start, **edits}), screenshot_scale=0.35)

    assert ink(fresh) > 1000
    assert differing(live, fresh, 12) < 10

    return differing(before, fresh, 12)


@pytest.mark.parametrize("create", [k3d.volume, k3d.mip])
def test_opacities_of_a_mask_cleared_and_given(create):
    start = {"mask": MASK, "samples": 64}

    assert _check(create, dict(start, mask_opacities=OPACITIES), {"mask_opacities": []}) > 100
    assert _check(create, dict(start, mask_opacities=[]), {"mask_opacities": OPACITIES}) > 100


@pytest.mark.parametrize("start, edits", [
    ({}, {"active_masks": [0, 1]}),
    ({"color_map_masks": COLORS}, {"active_masks": [0, 1], "mask": MASK}),
    ({"color_map_masks": [], "mask": MASK, "active_masks": [1, 2]}, {"color_map_masks": COLORS}),
    ({"color_map_masks": COLORS, "mask": MASK, "active_masks": [1, 2]}, {"color_map_masks": []}),
    ({"color_map_masks": COLORS, "mask": MASK, "active_masks": [1, 2]}, {"color_map_masks": COLORS[::-1]}),
    ({"color_map_masks": COLORS, "mask": MASK, "active_masks": [1, 2]}, {"active_masks": []}),
])
def test_a_slice_and_its_labels(start, edits):
    _check(k3d.volume_slice, dict(slice_x=5, slice_y=4, slice_z=6, mask_opacity=1.0, **start), edits)
