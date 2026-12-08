"""Robot-camera insets must leave room for the scene and retain exact pixels."""

import unittest

import numpy as np

from robot_camera import decorate_robot_view, inset_layout


class RobotCameraLayoutTests(unittest.TestCase):
    def assert_safe(self, width, height, layout):
        occupied = 0
        for name, (left, top, w, h) in layout.items():
            with self.subTest(panel=name):
                self.assertGreaterEqual(left, 12)
                self.assertGreaterEqual(top, 12)
                self.assertLessEqual(left + w, width - 12)
                self.assertLessEqual(top + h, height - 12)
                self.assertGreater(w, 0)
                self.assertGreater(h, 0)
                occupied += w * h
                if name == 'robot':
                    self.assertLessEqual(w, 320)
                    self.assertLessEqual(abs((h - 36) - w * 9 / 16), .5)
        self.assertLessEqual(occupied, .28 * width * height)
        if 'map' in layout and 'robot' in layout:
            _, map_top, _, map_height = layout['map']
            _, robot_top, _, _ = layout['robot']
            self.assertGreaterEqual(robot_top, map_top + map_height + 12)

    def test_normal_window_keeps_both_panels_compact(self):
        layout = inset_layout(1280, 960)
        self.assertEqual(layout['map'], (1088, 12, 180, 220))
        self.assertEqual(layout['robot'], (948, 244, 320, 216))
        self.assert_safe(1280, 960, layout)

    def test_high_dpi_does_not_scale_panels_to_cover_scene(self):
        layout = inset_layout(3840, 2160)
        self.assertEqual(layout['map'][2:], (180, 220))
        self.assertEqual(layout['robot'][2:], (320, 216))
        self.assert_safe(3840, 2160, layout)

    def test_short_window_shrinks_map_then_prioritizes_robot(self):
        layout = inset_layout(800, 400)
        self.assertEqual(layout['map'][2:], (120, 160))
        self.assert_safe(800, 400, layout)
        shorter = inset_layout(800, 300)
        self.assertNotIn('map', shorter)
        self.assertIn('robot', shorter)
        self.assertEqual(shorter['robot'][1], 12)
        self.assert_safe(800, 300, shorter)

    def test_size_matrix_has_no_overlap_overflow_or_excessive_area(self):
        for width in (0, 144, 199, 200, 320, 500, 800, 1920):
            for height in (0, 176, 179, 180, 240, 400, 720, 1440):
                with self.subTest(width=width, height=height):
                    layout = inset_layout(width, height)
                    self.assert_safe(width, height, layout)
                    if width < 200 or height < 180:
                        self.assertNotIn('robot', layout)

    def test_visibility_flags_and_missing_history_are_independent(self):
        for show_map in (False, True):
            for show_robot in (False, True):
                for has_history in (False, True):
                    layout = inset_layout(1280, 960, show_map, show_robot, has_history)
                    self.assertEqual('map' in layout, show_map and has_history)
                    self.assertEqual('robot' in layout, show_robot)
                    self.assert_safe(1280, 960, layout)
        self.assertEqual(inset_layout(1280, 960, show_map=False)['robot'][1], 12)

    def test_invalid_dimensions_are_explicit(self):
        for value in (-1, 12.5, float('nan'), True):
            with self.subTest(value=value), self.assertRaises(ValueError):
                inset_layout(value, 300)

    def test_title_preserves_image_and_does_not_mutate_input(self):
        image = np.arange(48 * 80 * 3, dtype=np.uint8).reshape(48, 80, 3)
        saved = image.copy()
        live = decorate_robot_view(image, step=15)
        replay = decorate_robot_view(image, step=15, reviewing=True)
        self.assertEqual(live.shape, (84, 80, 3))
        self.assertEqual(live.dtype, np.uint8)
        np.testing.assert_array_equal(live[36:], image)
        np.testing.assert_array_equal(replay[36:], image)
        np.testing.assert_array_equal(image, saved)
        self.assertFalse(np.array_equal(live[:36], replay[:36]))
        live[36] = 0
        np.testing.assert_array_equal(image, saved)

    def test_title_supports_small_images_and_large_steps(self):
        for width in (1, 32, 104, 320):
            with self.subTest(width=width):
                image = np.zeros((9, width, 3), dtype=np.uint8)
                decorated = decorate_robot_view(image, step=10 ** 12)
                self.assertEqual(decorated.shape, (45, width, 3))
                np.testing.assert_array_equal(decorated[36:], image)
        self.assertEqual(decorate_robot_view(np.zeros((2, 2, 3), np.uint8)).shape,
                         (38, 2, 3))

    def test_invalid_pixels_do_not_get_silently_reinterpreted(self):
        for image in (np.zeros((10, 10)), np.zeros((10, 10, 4), np.uint8),
                      np.zeros((0, 10, 3), np.uint8), np.zeros((10, 10, 3), float)):
            with self.subTest(shape=image.shape), self.assertRaises(ValueError):
                decorate_robot_view(image)


if __name__ == '__main__':
    unittest.main()
