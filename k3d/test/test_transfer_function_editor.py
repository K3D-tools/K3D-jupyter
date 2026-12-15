import numpy as np

import k3d


def test_2d_normalized_color_map_and_opacity_function():
    cm = np.array([[0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], dtype=np.float32)
    of = np.array([[0.0, 0.0], [1.0, 1.0]], dtype=np.float32)

    editor = k3d.transfer_function_editor(color_map=cm)
    np.testing.assert_allclose(editor.color_map, cm)
    np.testing.assert_allclose(editor.opacity_function, [0.0, 0.0, 1.0, 1.0])

    editor_with_of = k3d.transfer_function_editor(color_map=cm, opacity_function=of)
    np.testing.assert_allclose(editor_with_of.opacity_function, of)


def test_2d_unnormalized_color_map_rescales_positions_only():
    cm = np.array(
        [[2.0, 0.5, 0.0, 0.0], [3.0, 0.25, 0.25, 0.0], [4.0, 0.0, 0.5, 0.0]],
        dtype=np.float32,
    )
    original = cm.copy()

    editor = k3d.transfer_function_editor(color_map=cm)

    expected = np.array(
        [[0.0, 0.5, 0.0, 0.0], [0.5, 0.25, 0.25, 0.0], [1.0, 0.0, 0.5, 0.0]],
        dtype=np.float32,
    )
    np.testing.assert_allclose(editor.color_map, expected)
    np.testing.assert_allclose(editor.opacity_function, [0.0, 0.0, 1.0, 1.0])
    np.testing.assert_array_equal(cm, original)


def test_2d_unnormalized_opacity_function_rescales_positions_only():
    of = np.array([[2.0, 0.2], [3.0, 0.5], [4.0, 0.8]], dtype=np.float32)
    original = of.copy()

    editor = k3d.transfer_function_editor(opacity_function=of)

    expected = np.array([[0.0, 0.2], [0.5, 0.5], [1.0, 0.8]], dtype=np.float32)
    np.testing.assert_allclose(editor.opacity_function, expected)
    np.testing.assert_array_equal(of, original)


def test_fortran_order_2d_inputs_rescale_without_mutating_caller():
    cm = np.asfortranarray(
        np.array([[2.0, 0.5, 0.0, 0.0], [4.0, 0.0, 0.5, 0.0]], dtype=np.float32)
    )
    of = np.asfortranarray(np.array([[2.0, 0.2], [4.0, 0.8]], dtype=np.float32))
    cm_orig, of_orig = cm.copy(), of.copy()

    editor = k3d.transfer_function_editor(color_map=cm, opacity_function=of)

    np.testing.assert_allclose(
        editor.color_map, [[0.0, 0.5, 0.0, 0.0], [1.0, 0.0, 0.5, 0.0]]
    )
    np.testing.assert_allclose(editor.opacity_function, [[0.0, 0.2], [1.0, 0.8]])
    np.testing.assert_array_equal(cm, cm_orig)
    np.testing.assert_array_equal(of, of_orig)


def test_nested_list_color_map_and_opacity_function():
    cm = [[2.0, 1.0, 0.0, 0.0], [4.0, 0.0, 0.0, 1.0]]
    of = [[2.0, 0.1], [4.0, 0.9]]

    editor = k3d.transfer_function_editor(color_map=cm, opacity_function=of)

    np.testing.assert_allclose(
        editor.color_map, [[0.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]]
    )
    np.testing.assert_allclose(editor.opacity_function, [[0.0, 0.1], [1.0, 0.9]])
