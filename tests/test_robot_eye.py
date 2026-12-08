"""First-person projection follows the displayed pose, not the overview."""
import unittest
import numpy as np
from viewer_3d import Maze3DViewer
from visual_history import ExplorationHistory


class RobotEyeTests(unittest.TestCase):
    def setUp(self):
        self.view = Maze3DViewer(20, [3, 3], [17, 17], open_window=False)

    def tearDown(self):
        self.view.close()

    def test_eye_rotates_with_car_and_leaves_main_camera_alone(self):
        v = self.view
        camera = v.mj.mj_name2id(v.model, v.mj.mjtObj.mjOBJ_CAMERA, 'robot_eye')
        original = (v.camera.lookat.copy(), v.camera.azimuth, v.camera.distance)
        for angle in (0., np.pi/2, np.pi, -np.pi/2):
            v.robot, v.heading = np.array([5., 7.]), angle
            v._update_robot()
            np.testing.assert_allclose(v.data.cam_xpos[camera][:2], [2.5, 3.5])
            forward = -v.data.cam_xmat[camera].reshape(3, 3)[:, 2]
            np.testing.assert_allclose(forward[:2]/np.linalg.norm(forward[:2]),
                                       [np.cos(angle), np.sin(angle)], atol=1e-8)
            self.assertLess(forward[2], 0.)
            self.assertLess(v.data.cam_xpos[camera][2], v.wall_height)
        np.testing.assert_array_equal(v.camera.lookat, original[0])
        self.assertEqual((v.camera.azimuth, v.camera.distance), original[1:])

    def test_seek_removes_future_walls_in_eye_scene(self):
        v = self.view
        history = ExplorationHistory(20, [3, 3], [17, 17])
        grid = np.full((20, 20), -1, np.int8)
        grid[2:10, 2:10] = 0
        for step in range(2):
            if step:
                grid[6, 6] = 1
            history.append(step=step, robot=[3, 3], grid=grid,
                           confidence=np.where(grid == -1, 0., 1.),
                           observation_count=(grid != -1).astype(np.uint32),
                           scan=[], planned_path=[], frontiers=[], target=None,
                           mode='explore', stage=0, elapsed=step, path_length=0.,
                           heading=step*np.pi/2)
        v.attach_history(history, inspector=False)
        v._replay_only = True
        option = v.mj.MjvOption()
        option.geomgroup[1] = 0
        scene = v.mj.MjvScene(v.model, maxgeom=1000)
        counts = []
        for index in (1, 0, 1):
            v._apply_recorded_frame(index)
            # Same entry points used by offscreen rendering; no GL required.
            camera = v.mj.MjvCamera()
            camera.type = v.mj.mjtCamera.mjCAMERA_FIXED
            camera.fixedcamid = 0
            v.mj.mjv_updateScene(v.model, v.data, option, None, camera,
                                v.mj.mjtCatBit.mjCAT_ALL, scene)
            self.assertEqual(scene.ngeom, 0)  # no car/start/goal visual marker
            v._fill_scene(scene, overlays=False)
            counts.append(scene.ngeom)
            self.assertEqual(v._known[6, 6], 1 if index else 0)
            self.assertAlmostEqual(v.heading, index*np.pi/2)
        self.assertGreater(counts[0], counts[1])
        self.assertEqual(counts[0], counts[2])

    def test_robot_eye_excludes_virtual_navigation_overlays(self):
        v = self.view
        grid = np.zeros((20, 20), np.int8)
        grid[:, 10] = 1
        v.render([3, 3], grid, frontiers=[[5, 5]], path=[[3, 3]], target=[6, 6])
        eye = v.mj.MjvScene(v.model, maxgeom=1000)
        overview = v.mj.MjvScene(v.model, maxgeom=1000)
        v._fill_scene(eye, clear=True, overlays=False)
        v._fill_scene(overview, clear=True)
        self.assertLess(eye.ngeom, overview.ngeom)
        original = eye.ngeom
        v.path = [np.array([3., 3.]), np.array([8., 8.])]
        v.frontiers = [np.array([8., 5.])]
        v._heatmap = True
        v._fill_scene(eye, clear=True, overlays=False)
        self.assertEqual(eye.ngeom, original)
        self.assertIsNone(v._robot_renderer)  # headless navigation allocates no GL


if __name__ == '__main__':
    unittest.main()
