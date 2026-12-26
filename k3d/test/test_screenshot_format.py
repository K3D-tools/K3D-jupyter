"""format and quality of fetch_screenshot, yield_screenshots and headless get_screenshot.

The encoding is checked in Python before anything reaches a browser, so a typo fails at the
call instead of coming back later as a PNG nobody asked for.
"""
import base64

import pytest

import k3d
from k3d.helpers import screenshot_encoding


@pytest.mark.parametrize("fmt,mime", [("png", "image/png"), ("PNG", "image/png"), ("webp", "image/webp"),
                                      ("jpeg", "image/jpeg"), ("jpg", "image/jpeg")])
def test_formats_map_to_their_mime_type(fmt, mime):
    assert screenshot_encoding(fmt) == (mime, None)


def test_quality_is_a_float_within_zero_and_one():
    assert screenshot_encoding("webp", 1) == ("image/webp", 1.0)
    assert screenshot_encoding("jpeg", 0.0) == ("image/jpeg", 0.0)

    for bad in (-0.1, 1.5):
        with pytest.raises(ValueError):
            screenshot_encoding("webp", bad)


def test_png_takes_no_quality():
    with pytest.raises(ValueError, match="lossless"):
        screenshot_encoding("png", 0.9)


def test_unknown_format_is_refused():
    with pytest.raises(ValueError, match="png, webp, jpeg"):
        screenshot_encoding("gif")


def _sent(plot, monkeypatch):
    messages = []
    monkeypatch.setattr(plot, "send", messages.append)
    return messages


def test_fetch_screenshot_defaults_to_png(monkeypatch):
    plot = k3d.plot()
    messages = _sent(plot, monkeypatch)

    plot.fetch_screenshot()

    assert messages == [{"msg_type": "fetch_screenshot", "request": 1, "only_canvas": False,
                         "mime": "image/png", "quality": None}]


def test_fetch_screenshot_passes_format_and_quality(monkeypatch):
    plot = k3d.plot()
    messages = _sent(plot, monkeypatch)

    plot.fetch_screenshot(True, format="webp", quality=0.9)

    assert messages[-1] == {"msg_type": "fetch_screenshot", "request": 1, "only_canvas": True,
                            "mime": "image/webp", "quality": 0.9}


def test_fetch_screenshot_refuses_a_bad_pair_before_sending(monkeypatch):
    plot = k3d.plot()
    messages = _sent(plot, monkeypatch)

    with pytest.raises(ValueError):
        plot.fetch_screenshot(format="png", quality=0.5)

    assert messages == []


def _feed(plot, payload=b"image"):
    # what the frontend does: set the trait to base64 of the encoded file
    plot.screenshot = base64.b64encode(payload).decode()


def test_bare_yield_screenshots_still_works_and_uses_png(monkeypatch):
    plot = k3d.plot()
    messages = _sent(plot, monkeypatch)
    received = []

    @plot.yield_screenshots
    def coroutine():
        for _ in range(2):
            plot.fetch_screenshot()
            received.append((yield))

    coroutine()
    _feed(plot, b"one")
    _feed(plot, b"two")

    assert received == [b"one", b"two"]
    assert [m["mime"] for m in messages] == ["image/png", "image/png"]


def test_yield_screenshots_format_applies_inside_and_ends_with_the_generator(monkeypatch):
    plot = k3d.plot()
    messages = _sent(plot, monkeypatch)

    @plot.yield_screenshots(format="webp", quality=0.95)
    def coroutine():
        plot.fetch_screenshot()
        yield
        # an explicit format inside still wins
        plot.fetch_screenshot(format="jpeg")
        yield

    coroutine()
    _feed(plot, b"a")
    _feed(plot, b"b")

    assert [(m["mime"], m["quality"]) for m in messages] == [("image/webp", 0.95), ("image/jpeg", None)]

    # the generator is finished: plain calls are PNG again
    plot.fetch_screenshot()

    assert messages[-1]["mime"] == "image/png"


def test_yield_screenshots_refuses_a_bad_pair_at_decoration():
    plot = k3d.plot()

    with pytest.raises(ValueError):
        plot.yield_screenshots(format="bmp")
