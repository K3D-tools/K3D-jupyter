"""Inputs at the edge of what Python takes: masks, subclasses of ndarray, empty and misnamed data."""
import warnings

import numpy as np
import pytest

import k3d

FIELD = np.arange(64, dtype=np.float32).reshape(4, 4, 4)
POINTS = np.arange(12, dtype=np.float32).reshape(4, 3)


def masked(data, above):
    hidden = np.ma.masked_greater(data, above)
    hidden.data[hidden.mask] = 1e20

    return hidden


@pytest.mark.parametrize("make, trait", [
    (lambda data: k3d.volume(data), "volume"),
    (lambda data: k3d.volume_slice(data), "volume"),
    (lambda data: k3d.surface(data[0]), "heights"),
    (lambda data: k3d.points(POINTS, attribute=data[0, 0]), "attribute"),
    (lambda data: k3d.texture(attribute=data[0]), "attribute"),
], ids=["volume", "volume_slice", "surface", "points", "texture"])
def test_a_masked_value_is_sent_as_nan(make, trait):
    data = masked(FIELD.copy(), 1)
    value = np.asarray(getattr(make(data), trait))

    assert np.isnan(value).any()
    assert np.nanmax(value) == 1


@pytest.mark.parametrize("dtype", [np.int16, np.uint8])
@pytest.mark.parametrize("factory", [k3d.volume, k3d.mip, k3d.volume_slice])
def test_a_masked_integer_volume_has_holes(factory, dtype):
    volume = factory(np.ma.masked_greater(np.arange(64, dtype=dtype).reshape(4, 4, 4), 9)).volume

    assert np.isnan(volume).sum() == 54
    assert np.nanmax(volume) == 9


def test_a_subclass_of_ndarray_does_not_warn(tmp_path):
    class Tagged(np.ndarray):
        pass

    stored = np.memmap(tmp_path / "points", np.float32, "w+", shape=(4, 3))

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        k3d.points(stored)
        k3d.points(POINTS.view(Tagged))


@pytest.mark.parametrize("make", [
    lambda: k3d.voxels(np.ones((2, 2, 2), np.uint8)),
    lambda: k3d.sparse_voxels([[0, 0, 0, 1]], [2, 2, 2]),
    lambda: k3d.mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]),
], ids=["voxels", "sparse_voxels", "mesh"])
def test_a_clone_keeps_the_callbacks(make):
    obj = make()
    obj.click_callback, obj.hover_callback = print, repr
    copy = obj.clone()

    assert (copy.click_callback, copy.hover_callback) == (print, repr)


FETCHES = {"screenshot": "yield_screenshots", "snapshot": "yield_snapshots", "gltf": "yield_gltfs"}


@pytest.mark.parametrize("trait", list(FETCHES))
def test_a_generator_may_end_before_its_first_yield(trait):
    plot = k3d.plot()

    @getattr(plot, FETCHES[trait])
    def nothing():
        return
        yield

    nothing()
    setattr(plot, trait, "QUJD")


@pytest.mark.parametrize("trait", list(FETCHES))
def test_a_generator_that_raises_lets_the_plot_go(trait):
    plot = k3d.plot()
    received = []

    def broken():
        received.append((yield))
        raise RuntimeError("mine")

    getattr(plot, FETCHES[trait])(broken)()

    with pytest.raises(RuntimeError, match="mine"):
        setattr(plot, trait, "QUJD")

    setattr(plot, trait, "REVG")
    assert len(received) == 1
    assert getattr(plot, "_screenshot_encoding", ("png", None)) == ("png", None)


def test_a_tick_older_than_the_time_set_here_is_let_go():
    plot = k3d.plot()
    before = plot._time_rev
    plot.time = 5.0
    plot.set_state({"time": 1.5, "_time_answer": [before, 1.5]})
    assert plot.time == 5.0

    plot.set_state({"time": 6.5, "_time_answer": [plot._time_rev, 6.5]})
    assert plot.time == 6.5

    # a widget linked in the page set the time after the tick, and both came in one message
    plot.set_state({"time": 8.0, "_time_answer": [before, 1.5]})
    assert plot.time == 8.0


def test_only_what_the_page_sent_before_a_correction_is_echoed(monkeypatch):
    plot = k3d.plot()
    plot.observe(lambda change: setattr(plot, "time", min(change.new, 0.5)), "time")
    sent = []
    send_state = plot.send_state
    monkeypatch.setattr(plot, "send_state", lambda key=None: (sent.append(key), send_state(key)))

    def answer(value, seen):
        sent.clear()
        plot.set_state({"time": value, "_time_answer": [plot._time_rev, value, seen]})

        return plot.time, "time" in sent

    first = plot._time_fix
    answer(0.8, first)
    assert plot.time == 0.5 and plot._time_fix == first + 1

    # on its way when the correction was made, and the page shows the correction since
    assert answer(0.2, first) == (0.2, True)
    # sent by a page that knows it: an echo would only pull a drag back
    assert answer(0.4, plot._time_fix) == (0.4, False)


def test_a_plot_takes_the_state_of_another():
    plot = k3d.plot(time=2.0)
    copy = k3d.plot()
    copy.set_state(plot.get_state())

    assert copy.time == 2.0


def test_contour_outside_the_data_is_empty():
    pytest.importorskip("pyvista")

    assert k3d.helpers.contour(FIELD, [-1, 1] * 3, [999]).n_points == 0


def test_poly_data_empty_and_misnamed():
    vtk = pytest.importorskip("vtk")

    assert k3d.vtk_poly_data(vtk.vtkPolyData()).vertices.shape == (0, 3)

    sphere = vtk.vtkSphereSource()
    sphere.Update()
    with pytest.raises(ValueError, match="no point array 'normal' in the poly data; it has .'Normals'"):
        k3d.vtk_poly_data(sphere.GetOutput(), color_attribute=("normal", 0, 1))


def test_the_box_of_points_masks_only_what_is_not_finite(monkeypatch):
    points = np.random.default_rng(0).random((1000, 3), np.float32)
    expected = np.stack([points.min(axis=0), points.max(axis=0)], axis=1).ravel()
    asked = []
    isfinite = np.isfinite
    monkeypatch.setattr(np, "isfinite", lambda a, *args: asked.append(np.size(a)) or isfinite(a, *args))

    np.testing.assert_allclose(k3d.points(points, point_size=1e-6).get_bounding_box(), expected, atol=1e-6)
    assert max(asked, default=0) < 1000

    gaps = np.concatenate([points, [[np.nan, 9, 9], [9, np.inf, 9]]]).astype(np.float32)
    np.testing.assert_allclose(k3d.points(gaps, point_size=1e-6).get_bounding_box(), expected, atol=1e-6)


def test_a_large_array_is_not_compared_element_by_element(monkeypatch):
    from traitlets import Undefined

    compared = []
    monkeypatch.setattr(type(Undefined), "__eq__", lambda self, other: compared.append(1) or self is other,
                        raising=False)
    texture = k3d.texture(attribute=np.zeros((50, 50), np.float32), color_map=[0, 0, 0, 0, 1, 1, 1, 1])
    assert len(compared) < 2500

    # edited in place and assigned again: still sent
    seen = []
    texture.observe(lambda change: seen.append(change), "attribute")
    values = texture.attribute
    values[0, 0] = 1
    texture.attribute = values
    assert len(seen) == 1
