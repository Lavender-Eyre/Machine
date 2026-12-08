"""Map extrusion must preserve unknown space, openings and actual motion."""
import unittest
from unittest.mock import patch

import numpy as np

from viewer_3d import Maze3DViewer, compact_trajectory, merged_rectangles


class MapGeometryTests(unittest.TestCase):
    def test_rectangles_exactly_cover_random_masks_and_doorways(self):
        rng = np.random.default_rng(7)
        masks = [rng.random((20, 30)) < .55 for _ in range(8)]
        wall = np.zeros((12, 12), bool)
        wall[3:8, 4] = True
        wall[7, 4:10] = True
        wall[5, 4] = False  # a door must stay open
        masks.extend([wall, np.ones((20, 30), bool), np.zeros((20, 30), bool)])
        for mask in masks:
            covered = np.zeros_like(mask, dtype=int)
            for x0, y0, x1, y1 in merged_rectangles(mask):
                covered[y0:y1, x0:x1] += 1
            np.testing.assert_array_equal(covered, mask.astype(int))

    def test_compaction_keeps_turns_reversals_and_distance(self):
        path = np.array([[0, 0], [1, 0], [1, 0], [2, 0], [2, 1],
                         [2, 2], [2, 1], [3, 2]], float)
        result = np.asarray(compact_trajectory(path))
        np.testing.assert_array_equal(result, [[0, 0], [2, 0], [2, 2], [2, 1], [3, 2]])
        self.assertAlmostEqual(np.linalg.norm(np.diff(path, axis=0), axis=1).sum(),
                               np.linalg.norm(np.diff(result, axis=0), axis=1).sum())


class ObservedSceneTests(unittest.TestCase):
    def setUp(self):
        try:
            import mujoco
        except ImportError:
            self.skipTest('MuJoCo is optional for 2D/headless navigation')
        self.viewer = Maze3DViewer(20, [2, 2], [18, 18], open_window=False)
        self.grid = np.full((20, 20), -1, np.int8)
        self.grid[1:8, 1:10] = 0
        self.grid[7, 1:8] = 1
        self.grid[7, 4] = 0

    def tearDown(self):
        if hasattr(self, 'viewer'):
            self.viewer.close()

    def test_only_observed_geometry_is_created_and_belief_is_not_modified(self):
        before = self.grid.copy()
        self.viewer.render([2, 2], self.grid, [[8, 6]], [[2, 2]], [8, 5])
        np.testing.assert_array_equal(self.grid, before)
        for value, boxes in self.viewer.rectangles.items():
            coverage = np.zeros_like(self.grid, dtype=bool)
            for x0, y0, x1, y1 in boxes:
                coverage[y0:y1, x0:x1] = True
            np.testing.assert_array_equal(coverage, self.grid == value)
        # Later discoveries add geometry; a change to free removes a wall.
        self.grid[7, 5] = 0
        self.grid[10, 12] = 1
        self.viewer.render([3, 2], self.grid, path=[[2, 2], [3, 2]])
        self.assertEqual(self.viewer._known[10, 12], 1)
        walls = self.viewer.rectangles[1]
        self.assertFalse(any(x0 <= 5 < x1 and y0 <= 7 < y1 for x0,y0,x1,y1 in walls))
        np.testing.assert_allclose(self.viewer.data.mocap_pos[0], [1.5, 1., 0.])

    def test_scene_builds_without_an_opengl_window(self):
        self.viewer.render([4, 2], self.grid, [[8, 6]], [[2, 2], [3, 2], [4, 2]], [8, 5])
        scene = self.viewer.mj.MjvScene(self.viewer.model, maxgeom=1000)
        self.viewer._fill_scene(scene, clear=True)
        self.assertGreater(scene.ngeom, 0)
        self.assertLess(scene.ngeom, 100)
        self.assertTrue(np.isfinite(scene.geoms[0].pos).all())

    def test_closed_scene_does_not_reopen_or_consume_new_data(self):
        self.viewer.close()
        # None would fail validation if render tried to restart the scene.
        self.assertFalse(self.viewer.render(None, None))
        self.assertFalse(self.viewer.is_running())

    def test_bad_geometry_parameters_are_rejected(self):
        for height in (0, -1, np.nan):
            with self.assertRaises(ValueError):
                Maze3DViewer(20, [1, 1], [5, 5], wall_height=height, open_window=False)
        with self.assertRaises(ValueError):
            self.viewer.render([2, 2], np.zeros((10, 10)))


if __name__ == '__main__':
    unittest.main(verbosity=2)
