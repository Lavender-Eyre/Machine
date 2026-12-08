"""Camera navigation affects only the view; doubled playback keeps geometry."""
import inspect
import unittest
import numpy as np

from viewer_3d import Maze3DViewer, hud_dimensions, motion_frames, replay_session


class DisplayControlsTests(unittest.TestCase):
    def test_horizontal_camera_pan_preserves_height_zoom_and_robot(self):
        view = Maze3DViewer(20, [2, 2], [18, 18], open_window=False)
        try:
            for azimuth in (0., 90., 110., 270.):
                view.camera.azimuth = azimuth
                start = view.camera.lookat.copy()
                distance = view.camera.distance
                robot = view.robot.copy()
                view._on_key(262)
                np.testing.assert_array_equal(view.camera.lookat, start)  # queued, not UI-thread mutation
                view._apply_camera_controls(view.camera)
                side = view.camera.lookat.copy()-start
                self.assertGreater(np.linalg.norm(side[:2]), 0.)
                self.assertEqual(view.camera.lookat[2], start[2])
                view._on_key(263)
                view._apply_camera_controls(view.camera)
                np.testing.assert_allclose(view.camera.lookat, start, atol=1e-10)
                view._on_key(265)
                view._apply_camera_controls(view.camera)
                forward = view.camera.lookat.copy()-start
                self.assertAlmostEqual(float(np.dot(side, forward)), 0.)
                view._on_key(264)
                view._apply_camera_controls(view.camera)
                np.testing.assert_allclose(view.camera.lookat, start, atol=1e-10)
                self.assertEqual(view.camera.distance, distance)
                np.testing.assert_array_equal(view.robot, robot)
        finally:
            view.close()

    def test_doubled_default_halves_translation_and_turn_duration(self):
        path = [[8., 0.], [8., 8.], [4., 8.]]
        old = list(motion_frames([0., 0.], 0., path, speed=16.))
        new = list(motion_frames([0., 0.], 0., path))
        self.assertAlmostEqual(sum(f[0] for f in old), 2*sum(f[0] for f in new))
        positions = np.vstack([[0., 0.], *[f[1] for f in new]])
        self.assertAlmostEqual(np.linalg.norm(np.diff(positions, axis=0), axis=1).sum(), 20.)
        np.testing.assert_array_equal(positions[-1], path[-1])
        import demo
        self.assertEqual(inspect.signature(demo.run).parameters['motion_speed'].default, 32.)
        self.assertEqual(inspect.signature(Maze3DViewer).parameters['motion_speed'].default, 32.)
        self.assertEqual(inspect.signature(replay_session).parameters['speed'].default, 32.)

    def test_compact_hud_leaves_most_of_scene_available(self):
        width, height = hud_dimensions(1280, 960)
        self.assertLess(width*height, .04*1280*960)
        self.assertLess(width*height, .4*300*420)
        self.assertIsNone(hud_dimensions(0, 0))


if __name__ == '__main__':
    unittest.main()
