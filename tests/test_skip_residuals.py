"""Skip tiny optional cleanup trips without hiding branches or unknown goals."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use('Agg')
import demo
from astar import AStar
from frontier import FrontierDetector
from sensor import RaySensor


class GeometryOnly:
    range = 12
    directions = RaySensor(None).directions

    @property
    def env(self):
        raise AssertionError('Online planning accessed ground truth')

    def scan(self, *args):
        raise AssertionError('Candidate scoring executed the live sensor')


class ResidualSkippingTests(unittest.TestCase):
    def setUp(self):
        self.sensor, self.astar = GeometryOnly(), AStar()
        self.grid = np.ones((7, 52), dtype=np.int8)
        self.grid[3, 1:46] = 0
        self.grid[3, 46] = -1

    def test_far_tiny_patch_skipped_without_failed_blacklist(self):
        detector = FrontierDetector(residual_cell_limit=6)
        before = self.grid.copy()
        target = detector.select_viewpoint((1, 3), detector.detect(self.grid),
                                           self.grid, self.sensor, self.astar,
                                           exhaustive=True)
        self.assertIsNone(target)
        self.assertGreater(detector.ignored_view_count, 0)
        self.assertIn(3 * self.grid.shape[1] + 46, detector.ignored_unknown_cells)
        self.assertFalse(detector.failed)
        np.testing.assert_array_equal(self.grid, before)

    def test_nearby_tiny_patch_is_not_a_standalone_destination(self):
        detector = FrontierDetector(residual_cell_limit=6)
        target = detector.select_viewpoint((44, 3), detector.detect(self.grid),
                                           self.grid, self.sensor, self.astar,
                                           exhaustive=True)
        self.assertIsNone(target)
        self.assertGreater(detector.ignored_view_count, 0)

    def test_explicit_complete_mode_restores_patch_on_unchanged_map(self):
        detector = FrontierDetector(residual_cell_limit=6)
        clusters = detector.detect(self.grid)
        for allow in (False, True, False):
            target = detector.select_viewpoint((1, 3), clusters, self.grid,
                                               self.sensor, self.astar,
                                               exhaustive=True, allow_low_gain=allow)
            if allow:
                self.assertIsNotNone(target)
                self.assertTrue(all(self.grid[y, x] == 0
                                    for x, y in detector.best_path))
            else:
                self.assertIsNone(target)

    def test_small_visible_gain_can_open_large_unknown_branch(self):
        # Only a few cells beyond a narrow bend fit in the simulated rays.
        # Their UNKNOWN connected component continues into a much larger room.
        grid = np.ones((16, 46), dtype=np.int8)
        grid[7, 1:27] = 0
        grid[7, 27:32] = -1
        grid[7:14, 31] = -1
        grid[10:14, 31:44] = -1
        detector = FrontierDetector(residual_cell_limit=6)
        gain = detector.information_gain((26, 7), grid, self.sensor)
        self.assertGreater(gain, 0)
        self.assertLess(gain, detector.productive_gain)
        self.assertFalse(detector.is_residual_target((26, 7), grid, self.sensor))
        target = detector.select_viewpoint((1, 7), detector.detect(grid), grid,
                                           self.sensor, self.astar, exhaustive=True)
        self.assertIsNotNone(target)
        self.assertTrue(all(grid[y, x] == 0 for x, y in detector.best_path))

    def test_tiny_nearby_hole_does_not_enter_global_tour(self):
        grid = np.ones((16, 80), dtype=np.int8)
        grid[7, 1:56] = 0
        grid[6, 12] = -1
        grid[2:14, 56:78] = -1
        detector = FrontierDetector(residual_cell_limit=6)
        target = detector.select_viewpoint((10, 7), detector.detect(grid), grid,
                                           self.sensor, self.astar, exhaustive=True)
        self.assertIsNotNone(target)
        self.assertIn(6 * grid.shape[1] + 12, detector.ignored_unknown_cells)
        self.assertGreater(len(detector.planned_views), 0)
        self.assertFalse(detector.is_residual_target(target, grid, self.sensor))
        for point in detector.planned_views:
            self.assertFalse(detector.is_residual_target(point, grid, self.sensor))

    def test_tiny_bridge_to_free_island_and_large_unknown_region_is_kept(self):
        grid = np.ones((9,60),dtype=np.int8)
        grid[4,1:15] = 0
        grid[4,15] = -1
        grid[4,16:39] = 0
        grid[2:7,39:58] = -1
        detector = FrontierDetector(residual_cell_limit=6)
        target = detector.select_viewpoint((1,4),detector.detect(grid),grid,self.sensor,
                                           self.astar,exhaustive=True)
        self.assertIsNotNone(target)
        self.assertEqual(detector.best_gain,1)
        self.assertFalse(detector.is_residual_target(target,grid,self.sensor))
        grid[2:7,39:58] = 1
        target = detector.select_viewpoint((1,4),detector.detect(grid),grid,self.sensor,
                                           self.astar,exhaustive=True)
        self.assertIsNone(target)  # bridge only leads to an already-seen dead end

    @staticmethod
    def room(goal):
        np.random.seed(7)
        env = demo.Maze2D(size=32)
        env.map[:] = 1
        env.map[2:-2, 2:-2] = 0
        env.start = np.array([3., 3.])
        env.goal = np.asarray(goal, dtype=float)
        return env

    def run_ignored_fixture(self, goal, deferred=False):
        env, allowed = self.room(goal), []

        class InitiallyIgnored(FrontierDetector):
            def select_viewpoint(self, *args, **kwargs):
                allow = bool(kwargs.get('allow_low_gain', False))
                allowed.append(allow)
                if not allow:
                    # Reproduce a normal exploration audit that has only
                    # optional small patches, with a still-unknown goal.
                    self.ignored_view_count = 1
                    self.ignored_unknown_cells = {0}
                    self.deferred_count = int(deferred)
                    self.ignored_only = deferred
                    self.max_gain = 1
                    self.best_path = []
                    self.planned_views = []
                    return None
                return super().select_viewpoint(*args, **kwargs)

        with patch.object(demo, 'Maze2D', return_value=env), \
                patch.object(demo, 'FrontierDetector', InitiallyIgnored), \
                contextlib.redirect_stdout(io.StringIO()):
            result = demo.run(render=False, output=None, benchmark=False,
                              max_steps=500)
        return result, allowed

    def test_known_goal_is_reached_without_forcing_coverage_floor_cleanup(self):
        (status, _, dataset), allowed = self.run_ignored_fixture((8., 3.))
        self.assertEqual(status, 'goal_reached')
        self.assertTrue(allowed)
        self.assertNotIn(True, allowed)
        self.assertFalse(dataset.metrics['complete_coverage_requested'])
        self.assertIsNone(dataset.metrics['return_reason'])

    def test_switch_to_unknown_goal_search_retries_unfiltered_before_return(self):
        (status, _, dataset), allowed = self.run_ignored_fixture((26., 26.))
        self.assertEqual(allowed[0], False)
        self.assertIn(True, allowed)
        self.assertEqual(status, 'goal_reached')
        self.assertIsNone(dataset.metrics['return_reason'])

    def test_low_map_coverage_does_not_force_deferred_residues(self):
        (status, coverage, dataset), allowed = self.run_ignored_fixture((8.,3.), deferred=True)
        self.assertLess(coverage, .94)
        self.assertEqual(status, 'goal_reached')
        self.assertNotIn(True, allowed)
        self.assertEqual(dataset.metrics['completion_reason'], 'tiny_residual_regions_skipped')
        self.assertEqual(dataset.metrics['residual_unknown_cells_at_switch'], 1)


if __name__ == '__main__':
    unittest.main(verbosity=2)
