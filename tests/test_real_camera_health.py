"""A live HTTP stream is not evidence that the field of view is usable."""
import unittest
import numpy as np
from arm_lab.real_bridge import HardwareError
from arm_lab.real_web import check_monitor_image


class RealCameraHealthTests(unittest.TestCase):
    def test_black_camera_with_small_corrupt_strip_is_not_usable(self):
        image = np.zeros((480, 640, 3), np.uint8)
        image[0, :80] = 255
        with self.assertRaises(HardwareError):
            check_monitor_image(image)

    def test_normal_lit_table_is_usable(self):
        image = np.full((480, 640, 3), 180, np.uint8)
        image[200:230, 280:310] = [0, 0, 255]
        check_monitor_image(image)
