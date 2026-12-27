"""additional_js_code reaches the page whole, whatever the HTML parser would make of it."""
from html.parser import HTMLParser

import pytest

import k3d

pytestmark = pytest.mark.usefixtures("bundle")


class Scripts(HTMLParser):
    def __init__(self):
        super().__init__()
        self.found = []

    def handle_starttag(self, tag, attrs):
        if tag == "script":
            self.found.append("")

    def handle_data(self, data):
        if self.lasttag == "script" and self.found:
            self.found[-1] += data


@pytest.mark.parametrize("snapshot_type", ["full", "online", "inline"])
@pytest.mark.parametrize("written, sent", [
    ('m = "</script>";', 'm = "\\x3C/script>";'),
    ('m = "</SCRIPT >";', 'm = "\\x3C/SCRIPT >";'),
    ('m = "<!-- <script>";', 'm = "\\x3C!-- <script>";'),
    ('m = a < b; // <!-- <b>', 'm = a < b; // <!-- <b>'),
])
def test_a_script_tag_in_the_code_does_not_end_the_script(written, sent, snapshot_type):
    plot = k3d.plot(additional_js_code=written, snapshot_type=snapshot_type)
    page = Scripts()
    page.feed(plot.get_snapshot(additional_js_code="after();"))

    whole = [script for script in page.found if sent in script]

    assert len(whole) == 1
    assert "after();" in whole[0].split(sent)[1]
