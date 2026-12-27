"""A click on a slice names the voxel drawn under the pointer, and its value."""
import numpy as np
import pytest

import k3d

from .live_edit import js, shot

BOX = [-1, 1, -1, 1, -1, 1]

CLICK = """
var slice = K3DInstance.getWorld().K3DObjects.children[0], out = [], Vector3 = slice.position.constructor;
var id = K3DInstance.on(K3DInstance.events.OBJECT_CLICKED, function (p) { out.push([p.coord, p.value]); });

slice.startInteraction();
arguments[0].forEach(function (at) {
    slice.interactions.onClick({
        object: slice, point: new Vector3(at[0], at[1], 0), faceIndex: 4, distance: 1,
        face: { a: 0, b: 1, c: 2, normal: new Vector3(0, 0, 1) },
    });
});
slice.stopInteraction();
K3DInstance.off(K3DInstance.events.OBJECT_CLICKED, id);

return out;
"""


def _clicks(volume, **kwargs):
    """[x, y] in voxels, the coordinate and the value reported, for points all over the slice."""
    shot(k3d.volume_slice(volume, slice_x=-1, slice_y=-1, slice_z=1, bounds=BOX, **kwargs), screenshot_scale=0.3)
    points = [(x, y) for x in np.linspace(-0.98, 0.98, 15) for y in np.linspace(-0.98, 0.98, 15)]
    height, width = volume.shape[1:3]
    voxels = [[int((x + 1) / 2 * width), int((y + 1) / 2 * height)] for x, y in points]

    return zip(voxels, js(CLICK, [[float(x), float(y)] for x, y in points]))


def test_a_click_names_the_voxel_under_it():
    volume = np.arange(60, dtype=np.float32).reshape(3, 4, 5)

    for (x, y), (coord, value) in _clicks(volume, interpolation=0):
        assert coord == [x, y, 1]
        assert value == volume[1, y, x]


@pytest.mark.parametrize("channels", [3, 4])
def test_a_click_on_a_colour_slice_reports_the_colour(channels):
    volume = np.random.RandomState(0).randint(0, 256, (3, 4, 5, channels)).astype(np.uint8)

    for (x, y), (coord, value) in _clicks(volume):
        assert coord == [x, y, 1]
        assert value == volume[1, y, x].tolist()
