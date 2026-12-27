"""The time of the plot in the browser: when it is set, autoplay, keyframes, the colour legend."""
import numpy as np
import pytest

import k3d

from .plot_compare import prepare

VERTICES = np.array([[-1, 0, -1], [1, 0, -1], [1, 0, 1]], np.float32)
MAP = np.array([0, 1, 0, 0, 1, 0, 1, 0], np.float32)
TRAITS = ("time", "time_speed", "time_interpolation", "camera_animation", "grid_visible", "colorbar_object_id")


def triangle(**kw):
    return k3d.mesh(VERTICES, [[0, 1, 2]], side="double", **kw)


def mapped(color_range):
    obj = triangle(attribute=[0, 0.5, 1], color_map=MAP, color_range=[0, 1])
    obj.color_range = color_range

    return obj


def _js(code, *args):
    return pytest.headless.browser.execute_script(code, *args)


def _sync():
    pytest.headless.sync(hold_until_refreshed=True)


def _time():
    return _js("return K3DInstance.parameters.time")


def _color():
    return _js("return K3DInstance.getWorld().K3DObjects.children[0].material.color.getHexString()")


def _legend():
    return _js("""const node = document.querySelector('.colorMapLegend');
        return node && {
            y1: node.querySelector('linearGradient').getAttribute('y1'),
            ticks: Array.from(node.querySelectorAll('g')).map((g) => [
                g.children[1].innerHTML, 1 - (g.getAttribute('pos_y') - 5) / 90]),
        };""")


@pytest.fixture
def plot():
    prepare()

    before = {name: getattr(pytest.plot, name) for name in TRAITS}
    pytest.plot.time = 0.0
    pytest.plot.colorbar_object_id = -1

    yield pytest.plot

    _js("K3DInstance.stopAutoPlay()")

    while pytest.plot.objects:
        pytest.plot -= pytest.plot.objects[-1]

    for name, value in before.items():
        setattr(pytest.plot, name, value)

    _sync()


def test_time_set_before_the_series_is_kept(plot):
    _sync()
    plot.time = 5.0
    _sync()
    plot += triangle(color={"0": 0xFF0000, "5": 0x0000FF, "10": 0x00FF00})
    _sync()

    assert _time() == 5
    assert _color() == "0000ff"


def test_keyframes_closer_than_a_millisecond(plot):
    unit = 1e-4
    plot += triangle(color={0: 0xFF0000, unit: 0x00FF00, 2 * unit: 0x0000FF})
    _sync()
    seen = []

    for step in range(3):
        plot.time = step * unit
        _sync()
        seen.append(_color())

    assert seen == ["ff0000", "00ff00", "0000ff"]


@pytest.mark.parametrize("factory, position", [(k3d.text, [0, 0, 0, 1, 0, 1]), (k3d.text2d, [0.1, 0.1, 0.6, 0.6])])
def test_lists_of_texts_change_at_the_half(plot, factory, position):
    obj = factory(text=["one", "two"], position=position, is_html=True)
    obj.text = {"0": ["one", "two"], "1": ["three", "four"]}
    plot += obj
    _sync()
    seen = []

    for time in (0.3, 0.7):
        plot.time = time
        _sync()
        seen.append(_js("return K3DInstance.getWorld().ObjectsById[arguments[0]]"
                        ".domElements.map((e) => e.innerHTML)", obj.id))

    assert seen == [["one", "two"], ["three", "four"]]


def test_camera_animation_holds_without_interpolation(plot):
    before = plot.camera
    plot.time_interpolation = False
    plot.camera_animation = {0: [2, -3, 1, 0, 0, 0, 0, 0, 1], 1: [-2, -3, 1, 0, 0, 0, 0, 0, 1]}
    _sync()
    plot.time = 0.5
    _sync()

    held = _js("return K3DInstance.getWorld().camera.position.x")
    plot.camera_animation = []
    plot.camera = before

    assert held == pytest.approx(2)


def _play(steps):
    """Autoplay on a hand-driven clock: `steps` are (milliseconds, code to run after the frame)."""
    return _js("""
        const real = window.requestAnimationFrame;
        const frames = [];
        const seen = [];
        window.requestAnimationFrame = (f) => frames.push(f);
        try {
            K3DInstance.startAutoPlay();
            arguments[0].forEach(([time, code]) => {
                frames.splice(0).forEach((f) => f(time));
                seen.push(K3DInstance.parameters.time);
                if (code) { new Function('K3D', code)(K3DInstance); }
            });
        } finally {
            K3DInstance.stopAutoPlay();
            window.requestAnimationFrame = real;
        }
        return seen;""", steps)


def test_autoplay_wraps_to_the_first_keyframe(plot):
    plot += triangle(color={"-2": 0xFF0000, "2": 0x0000FF})
    _sync()

    assert _play([[0, None], [1500, None], [3000, None]]) == pytest.approx([0, 1.5, -1])


def test_autoplay_keeps_a_time_and_a_speed_set_meanwhile(plot):
    plot += triangle(color={"0": 0xFF0000, "100": 0x0000FF})
    _sync()

    seen = _play([[0, None], [1000, "K3D.setTimeSpeed(3)"], [2000, "K3D.setTime(50)"], [3000, None]])
    _js("K3DInstance.setTimeSpeed(1)")

    assert seen == pytest.approx([0, 1, 4, 53])


@pytest.mark.parametrize("color_range", [[0, 1], [0, 1.5], [0, 15], [0, 0.03], [-20, 1000]])
def test_legend_ticks_say_where_they_are(plot, color_range):
    plot += mapped(color_range)
    _sync()

    low, high = color_range
    ticks = _legend()["ticks"]

    assert len(ticks) >= 4

    for text, place in ticks:
        assert float(text) == pytest.approx(low + place * (high - low), abs=(high - low) * 1e-3)


def test_legend_follows_a_reversed_range(plot):
    obj = mapped([0.0, 2.0])
    plot += obj
    _sync()
    before = _legend()["y1"]
    obj.color_range = [2.0, 0.0]
    _sync()

    assert _legend()["y1"] != before


def test_legend_follows_a_range_series(plot):
    plot += mapped({"0": [0.0, 1.0], "1": [0.0, 5.0]})
    _sync()
    assert float(_legend()["ticks"][-1][0]) == 1

    plot.time = 1.0
    _sync()
    assert float(_legend()["ticks"][-1][0]) == 5


def test_automatic_legend_takes_the_first_object_with_a_range(plot):
    first, second = mapped([0.0, 1.0]), mapped([0.0, 5.0])
    plot += first
    plot += second
    _sync()
    plot.colorbar_object_id = second.id
    _sync()
    assert float(_legend()["ticks"][-1][0]) == 5

    plot.colorbar_object_id = -1
    _sync()
    assert float(_legend()["ticks"][-1][0]) == 1

    plot -= first
    _sync()
    assert float(_legend()["ticks"][-1][0]) == 5
