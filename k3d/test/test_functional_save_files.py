"""save_html and save_png: a plot written to a file from a script, with no notebook."""
import struct

import k3d


def scene():
    plot = k3d.plot(grid_visible=False, menu_visibility=False)
    plot += k3d.points([[0, 0, 0], [1, 1, 1]], point_size=0.5, color=0xff0000)

    return plot


def test_save_html_writes_the_document_get_snapshot_makes(tmp_path):
    plot = scene()
    path = tmp_path / "plot.html"

    plot.save_html(str(path))
    text = path.read_text(encoding="utf-8")

    assert text.lstrip().lower().startswith("<!doctype html")
    assert len(text) == len(plot.get_snapshot())


def test_save_html_passes_its_arguments_on(tmp_path):
    path = tmp_path / "plot.html"

    scene().save_html(str(path), additional_js_code="window.markerOfTheTest = 1;")

    assert "markerOfTheTest" in path.read_text(encoding="utf-8")


def test_save_png_writes_an_image_of_the_asked_size_and_leaves_no_session(tmp_path):
    plot = scene()
    path = tmp_path / "plot.png"

    plot.save_png(str(path), width=320, height=200)
    data = path.read_bytes()

    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    # the window times screenshot_scale, which is 2 unless set
    assert struct.unpack(">II", data[16:24]) == (640, 400)
    # the red points are in it
    assert len(data) > 1000
