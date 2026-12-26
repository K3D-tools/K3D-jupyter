"""A snapshot on a page whose content security policy refuses blob workers."""
import base64

import numpy as np
import pytest

import k3d

# what such a page gives: a Worker that is refused and never answers
OPEN = """
const done = arguments[arguments.length - 1];
const bytes = Uint8Array.from(atob(arguments[0]), (c) => c.charCodeAt(0));
const RealWorker = window.Worker;
const target = document.createElement('div');
target.style = 'width:300px;height:200px';
document.body.appendChild(target);
window.Worker = function () { return { postMessage() {}, terminate() {}, addEventListener() {} }; };

function finish(result) {
    window.Worker = RealWorker;
    target.remove();
    done(result);
}

setTimeout(() => finish('nothing after 10 s'), 10000);
require(['k3d'], (K3D) => K3D.CreateK3DAndLoadBinarySnapshot(bytes.buffer, target).then((plot) => {
    const loaded = Object.keys(plot.getWorld().ObjectsListJson).length;
    plot.disable();
    finish(loaded);
}, (e) => finish(String(e))));
"""


def test_a_snapshot_opens_where_workers_are_refused():
    plot = k3d.plot(grid_visible=False)
    # large enough for the asynchronous decoder to take a worker
    plot += k3d.points(np.random.RandomState(0).rand(50000, 3).astype(np.float32), point_size=0.1)
    snapshot = base64.b64encode(plot.get_binary_snapshot()).decode("ascii")

    assert pytest.headless.browser.execute_async_script(OPEN, snapshot) == 1
