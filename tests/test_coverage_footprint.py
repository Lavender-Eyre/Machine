"""Offline coverage references must use the online disk geometry."""
import unittest

import numpy as np

from coverage_benchmark import CoverageBenchmark


def directions(count=32):
    angles = np.linspace(0., 2*np.pi, count, endpoint=False)
    return np.column_stack((np.cos(angles), np.sin(angles)))


class CoverageFootprintTests(unittest.TestCase):
    def test_disk_reference_preserves_all_raw_free_coverage_targets(self):
        grid = np.ones((7, 7), dtype=np.int8)
        grid[1:6, 1:6] = 0
        calc = CoverageBenchmark(grid, (2, 2), (4, 4), 12, directions(),
                                 robot_radius=.6, safety_margin=.05)
        result = calc.calculate(10., grid, True, exact_seconds=0.)
        self.assertEqual(result['required_free_cells'], 25)
        self.assertEqual(result['navigable_observation_poses'], 9)
        self.assertEqual(result['observable_required_cells'], 25)
        self.assertEqual(result['reference_coverage'], 1.)
        self.assertTrue(result['comparable'])
        self.assertEqual(result['robot_radius'], .6)
        self.assertEqual(result['safety_margin'], .05)
        self.assertAlmostEqual(result['effective_clearance'], .65)
        self.assertIn('disk', result['grid_model'])
        route = result['reference_route']
        self.assertTrue(calc.astar.path_is_free(route[0], route[1:], grid))
        observed = 0
        for point in route:
            observed |= calc.scan_bits(point)
        self.assertEqual(observed.bit_count(), 25)

    def test_unobservable_targets_are_not_silently_removed(self):
        grid = np.ones((7, 7), dtype=np.int8)
        grid[1:6, 1:6] = 0
        # A zero-range sensor only observes its own cell. The disk cannot
        # occupy the 16 cells adjacent to walls; calling those cells covered
        # or dropping them from the denominator would change the task.
        calc = CoverageBenchmark(grid, (2, 2), (4, 4), 0, directions(),
                                 robot_radius=.6, safety_margin=.05)
        result = calc.calculate(10., grid, True, exact_seconds=0.)
        self.assertEqual(result['status'], 'coverage_unobservable_in_footprint_grid_model')
        self.assertEqual(result['required_free_cells'], 25)
        self.assertEqual(result['observable_required_cells'], 9)
        self.assertAlmostEqual(result['grid_model_observable_coverage'], 9/25)
        self.assertIsNone(result['reference_path_length'])
        self.assertIsNone(result['optimal_path_length'])
        self.assertIsNone(result['actual_to_reference_ratio'])
        self.assertFalse(result['comparable'])

    def test_goal_across_too_narrow_passage_is_not_point_robot_reference(self):
        grid = np.ones((9, 15), dtype=np.int8)
        grid[1:8, 1:6] = 0
        grid[1:8, 9:14] = 0
        grid[4, 5:10] = 0
        start, goal = (3, 4), (11, 4)
        point = CoverageBenchmark(grid, start, goal, 12, directions())
        disk = CoverageBenchmark(grid, start, goal, 12, directions(),
                                 robot_radius=.6, safety_margin=.05)
        point_result = point.calculate(50., grid, True, exact_seconds=0.)
        disk_result = disk.calculate(50., grid, False, exact_seconds=0.)
        self.assertIsNotNone(point_result['reference_path_length'])
        self.assertEqual(disk_result['status'], 'goal_unreachable_in_footprint_grid_model')
        self.assertEqual(disk_result['required_free_cells'], point_result['required_free_cells'])
        self.assertIsNone(disk_result['reference_path_length'])
        self.assertIsNone(disk_result['actual_to_reference_ratio'])

    def test_invalid_start_disk_is_reported_without_optimum(self):
        grid = np.ones((7, 7), dtype=np.int8)
        grid[1:6, 1:6] = 0
        calc = CoverageBenchmark(grid, (1, 1), (4, 4), 12, directions(),
                                 robot_radius=.6, safety_margin=.05)
        result = calc.calculate(10., grid, False, exact_seconds=0.)
        self.assertEqual(result['status'], 'invalid_start_for_footprint')
        self.assertIsNone(result['optimal_path_length'])
        self.assertFalse(result['comparable'])

    def test_large_disk_graph_and_shortcuts_use_same_swept_clearance(self):
        grid = np.ones((13, 15), dtype=np.int8)
        grid[1:12, 1:14] = 0
        grid[4:9, 6:9] = 1
        calc = CoverageBenchmark(grid, (2, 6), (12, 6), 5, directions(),
                                 robot_radius=.6, safety_margin=.05)
        result = calc.calculate(100., grid, True, exact_seconds=0.)
        self.assertIsNotNone(result['reference_path_length'])
        self.assertIsNone(result['optimal_path_length'])
        self.assertLessEqual(result['continuous_lower_bound'], result['reference_path_length'])
        self.assertTrue(calc.astar.path_is_free(result['reference_route'][0],
                                               result['reference_route'][1:], grid))
        for node, edges in enumerate(calc.adj):
            for other, _ in edges:
                self.assertTrue(calc.astar.motion_is_free(calc.points[node], calc.points[other], grid))

    def test_small_disk_can_still_use_single_cell_passage(self):
        grid = np.ones((5, 9), dtype=np.int8)
        grid[2, 1:8] = 0
        calc = CoverageBenchmark(grid, (1, 2), (7, 2), 12, directions(),
                                 robot_radius=.2, safety_margin=.05)
        result = calc.calculate(6., grid, True, exact_seconds=0.)
        self.assertEqual(result['reference_path_length'], 6.)
        self.assertEqual(result['optimal_path_length'], 6.)
        self.assertEqual(result['actual_to_optimal_ratio'], 1.)


if __name__ == '__main__':
    unittest.main()
