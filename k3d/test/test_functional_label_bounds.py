"""A label without a place leaves the other labels of its object in the browser's scene box."""
import numpy as np
import pytest

import k3d
from k3d.headless import get_headless_driver, k3d_remote

BOX = """
const box = K3DInstance.getSceneBoundingBox();
return [...box.min.toArray(), ...box.max.toArray()].map((v) => (Number.isFinite(v) ? v : String(v)));
"""
KNOWN = [[1, 2, 3], [4, 5, 6]]


@pytest.fixture(scope="module")
def remote():
    session = k3d_remote(k3d.plot(), get_headless_driver(), width=200, height=150, port=0)
    yield session
    session.close()


def box(remote, label):
    for old in list(remote.k3d_plot.objects):
        remote.k3d_plot -= old

    remote.k3d_plot += label
    remote.sync(hold_until_refreshed=True)

    return remote.browser.execute_script(BOX)


@pytest.mark.parametrize("bad", [[9, np.nan, 9], [np.inf, 9, 9], [np.nan] * 3], ids=["nan", "inf", "missing"])
@pytest.mark.parametrize("factory", [k3d.text, k3d.label])
def test_a_label_without_a_place_leaves_the_others_in_the_box(remote, factory, bad):
    label = factory(["a", "b", "c"], position=np.array([*KNOWN, bad], np.float32))

    assert np.allclose(box(remote, label), [1, 2, 3, 4, 5, 6])

    # the same after a live change of the positions
    label.position = np.array([bad, [0, 0, 0], KNOWN[0]], np.float32)
    remote.sync(hold_until_refreshed=True)

    assert np.allclose(remote.browser.execute_script(BOX), [0, 0, 0, 1, 2, 3])
