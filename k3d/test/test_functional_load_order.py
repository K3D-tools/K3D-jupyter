"""Loads finish in any order, and the plot still ends in the state asked for last.

A rebuild that takes long - a large isosurface, an image being decoded - used to land on top of
whatever had been done to the object while it was under way.
"""
import base64
from io import BytesIO

import numpy as np
import pytest
from PIL import Image

import k3d

from .plot_compare import prepare

# the way the widget delivers changes: one reload per message, nobody waits for the previous one
SEND = """
var id = arguments[0], json = K3DInstance.getWorld().ObjectsListJson[id];

function apply(change) {
    if (change === 'remove') { return K3DInstance.removeObject(id); }

    if (change.binary) {
        var bytes = Uint8Array.from(atob(change.binary), function (c) { return c.charCodeAt(0); });

        change = { binary: { data: bytes, shape: [bytes.length] } };
    }

    Object.assign(json, change);

    return K3DInstance.reload(json, change);
}

return Promise.all(arguments[1].map(apply)).then(function () { return true; });
"""
OBJECTS = "return [K3DInstance.getWorld().K3DObjects.children.length," \
          " Object.keys(K3DInstance.getWorld().ObjectsById).length];"

z, y, x = np.mgrid[:40, :40, :40]
FIELD = (-np.sqrt((x - 19.5) ** 2 + (y - 19.5) ** 2 + (z - 19.5) ** 2)).astype(np.float32)


def _image(size, colour, noise=False):
    pixels = np.random.default_rng(0).integers(0, 255, (size, size, 3), np.uint8) if noise \
        else np.zeros((size, size, 3), np.uint8)
    pixels[..., colour] = 255
    out = BytesIO()
    Image.fromarray(pixels).save(out, "PNG")

    return out.getvalue()


def _render():
    data = pytest.headless.get_screenshot(True)

    return np.asarray(Image.open(BytesIO(data)).convert("RGB")).astype(int)


def _shown(*objects):
    prepare()

    for obj in objects:
        pytest.plot += obj

    pytest.headless.sync(hold_until_refreshed=True)

    return _render()


def _surface(level):
    return k3d.marching_cubes(FIELD, level=level, color=0xFF0000, bounds=[-1, 1] * 3)


def _texture(image):
    return k3d.texture(image, "image/png", puv=np.float32([-1, -1, 0, 2, 0, 0, 0, 2, 0]))


def _send(obj, changes):
    pytest.headless.browser.execute_script(SEND, obj.id, changes)
    # nothing the test did went through the kernel, so it does not know the object is gone
    image, objects = _render(), pytest.headless.browser.execute_script(OBJECTS)
    pytest.headless.browser.execute_script("K3DInstance.removeObject(arguments[0])", obj.id)

    return image, objects


@pytest.mark.parametrize("changes, final, count", [
    ([{"level": -18}, {"level": -6}], -6, 1),
    ([{"level": -18}, {"color": 0x00FF00}, {"level": -6}, {"color": 0xFF0000}], -6, 1),
    ([{"level": -18}, {"visible": False}], None, 0),
    ([{"visible": False}, {"visible": True}, {"level": -6}], -6, 1),
    ([{"level": -18}, "remove"], None, 0),
], ids=["edited", "edited_twice", "hidden", "shown_again", "removed"])
def test_a_slow_rebuild_does_not_undo_what_came_after_it(changes, final, count):
    expected = _shown(*([] if final is None else [_surface(final)]))

    surface = _surface(-12)
    _shown(surface)
    image, objects = _send(surface, changes)

    np.testing.assert_array_equal(image, expected)
    assert objects == [count, count]


def test_a_large_image_does_not_land_on_the_small_one_set_after_it():
    expected = _shown(_texture(_image(8, 1)))

    texture = _texture(_image(8, 2))
    _shown(texture)
    image, objects = _send(texture, [
        {"binary": base64.b64encode(_image(2000, 0, noise=True)).decode()},
        {"binary": base64.b64encode(_image(8, 1)).decode()},
    ])

    np.testing.assert_array_equal(image, expected)
    assert objects == [1, 1]


LOAD = """
var good = K3DInstance.getWorld().ObjectsListJson[arguments[0]];
var broken = Object.assign({}, good, { id: 987654, vertices: null });
var after = Object.assign({}, good, { id: 987655 });

return K3DInstance.load({ objects: [broken, after] }).then(function () {
    var there = [987654, 987655].map(function (id) { return Boolean(K3DInstance.getObjectById(id)); });

    K3DInstance.removeObject(987655);

    return there;
}, function (e) { return String(e); });
"""


def test_an_object_that_cannot_be_built_does_not_take_the_next_ones_with_it():
    line = k3d.line([[0, 0, 0], [1, 1, 1]])
    _shown(line)

    assert pytest.headless.browser.execute_script(LOAD, line.id) == [False, True]
