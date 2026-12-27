import unittest

import numpy as np

from ..colormaps.basic_color_maps import Binary, Jet, Rainbow
from ..helpers import check_attribute_color_range, map_colors


class TestPythonColorMapping(unittest.TestCase):
    # Rainbow: for 0 - blue, for 1 - red

    def test_zeros(self):
        # given
        attribute = np.zeros(5)
        # when
        colors = map_colors(attribute, Rainbow)
        # then
        self.assertTrue((colors == np.ones(5, dtype=np.int32) * 0xFF).all())

    def test_ones(self):
        # given
        attribute = np.ones(5)
        # when
        # color range needed here, if uniform, range inferred as [1., 2.], which also gives all blue
        colors = map_colors(attribute, Rainbow, color_range=(0.0, 1.0))
        # then
        self.assertTrue((colors == np.ones(5, dtype=np.int32) * 0xFF0000).all())

    def test_gradient(self):
        # given
        attribute = np.array([0, 0.5, 1])
        # when
        colors = map_colors(attribute, Binary)
        # then
        self.assertTrue((colors == [0xFFFFFF, 0x7F7F7F, 0]).all())

    def test_equal_color_range_is_widened(self):
        self.assertEqual(check_attribute_color_range(np.zeros(3), [5.0, 5.0]), [5.0, 6.0])

        colors = map_colors(np.full(4, 5.0), Rainbow, color_range=(5.0, 5.0))
        self.assertTrue((colors == np.ones(4, dtype=np.int32) * 0xFF).all())

    def test_positions_outside_0_1_are_rescaled(self):
        # Jet places its stops between -1 and 1
        color_map = np.array(Jet, dtype=np.float32).reshape(-1, 4)
        original = color_map.copy()

        colors = map_colors(np.array([0, 0.5, 1]), color_map)

        self.assertEqual(colors.tolist(), [0x00008F, 0x87FF77, 0x7F0000])
        np.testing.assert_array_equal(color_map, original)


if __name__ == "__main__":
    unittest.main()
