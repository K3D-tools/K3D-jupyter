"""The snapshot saved from the panel holds additional_js_code whole, as the one from Python does."""
import pytest

from .plot_compare import prepare


@pytest.mark.parametrize("written", [
    'window.told = "</script>";',
    'window.told = "<!-- <script>";',
])
def test_a_script_tag_in_the_code_does_not_end_the_script(written):
    prepare()

    result = pytest.headless.browser.execute_script("""
        var before = K3DInstance.parameters.additionalJsCode;
        K3DInstance.parameters.additionalJsCode = arguments[0] + "/*mark*/";

        try {
            var page = new DOMParser().parseFromString(K3DInstance.getHTMLSnapshot(1), "text/html");
        } finally {
            K3DInstance.parameters.additionalJsCode = before;
        }

        var whole = Array.from(page.scripts).filter(function (s) {
            return s.text.indexOf("window.told") !== -1 && s.text.indexOf("/*mark*/") !== -1;
        });

        if (whole.length !== 1) { return whole.length; }

        // the code runs to the value that was written
        return (0, eval)(whole[0].text.match(/window\\.told = (".*?");/)[1]);
    """, written)

    assert result == written.split('"')[1]
