"""A screenshot with the overlays asks for no file the package does not hold."""
import pytest

import k3d

from .plot_compare import prepare


def test_a_full_screenshot_fetches_no_font():
    prepare()
    pytest.plot += k3d.text2d(r"\int_0^1 x^2 dx", position=(0.1, 0.1))
    pytest.headless.sync(hold_until_refreshed=True)
    pytest.headless.browser.execute_script("performance.clearResourceTimings();")

    image = pytest.headless.get_screenshot(False)
    asked = pytest.headless.browser.execute_script(
        "return performance.getEntriesByType('resource').map(function (e) { return e.name; })"
        ".filter(function (name) { return /KaTeX_/.test(name); });")

    assert len(image) > 1000
    assert asked == []
