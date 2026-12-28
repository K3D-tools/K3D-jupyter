"""'Snapshot HTML' of the panel saves a file that stands alone, whatever the plot embeds as."""
import time

import pytest

import k3d
from k3d.headless import get_headless_driver, k3d_remote

SAVE = """
var made = URL.createObjectURL;

window.saved = null;
// the viewer's source, as the kernel or the page's own script tag hands it over
window.k3dCompressed = 'VIEWER';
URL.createObjectURL = function (blob) {
    blob.text().then(function (text) { window.saved = {
            head: text.slice(0, 100),
            viewer: text.includes("window.k3dCompressed = 'VIEWER'"),
            linked: text.includes('unpkg.com'),
        }; });

    return made.call(URL, blob);
};

K3DInstance.gui.controllersRecursive().filter(function (c) { return c.property === 'snapshot'; })[0]
    .getValue().call();
"""


@pytest.mark.parametrize("snapshot_type", ["inline", "online", "full"])
def test_the_panel_saves_a_whole_document(snapshot_type):
    plot = k3d.plot(snapshot_type=snapshot_type)
    plot += k3d.points([[0, 0, 0]], point_size=0.5)
    remote = k3d_remote(plot, get_headless_driver(), width=300, height=200, port=0)

    try:
        remote.sync(hold_until_refreshed=True)
        assert remote.browser.execute_script("return K3DInstance.parameters.snapshotType") == snapshot_type

        remote.browser.execute_script(SAVE)
        deadline = time.monotonic() + 30
        saved = None

        while saved is None and time.monotonic() < deadline:
            time.sleep(0.1)
            saved = remote.browser.execute_script("return window.saved")

        assert saved is not None, "nothing was saved"
        assert saved["head"].lstrip().lower().startswith("<!doctype html"), saved["head"]
        # the viewer itself is in the file, not a link to it
        assert saved["viewer"] and not saved["linked"]
    finally:
        remote.close()
