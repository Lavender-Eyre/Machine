"""Finite-footprint regression tests, including continuous corner geometry."""
from collections import deque
import unittest

import numpy as np

from astar import AStar


class RobotFootprintTests(unittest.TestCase):
    def test_center_path_cannot_sweep_a_wall_or_unknown_cell(self):
        grid = np.zeros((8, 8), dtype=np.int8)
        planner = AStar(robot_radius=0.2, safety_margin=0.05)
        for forbidden in (-1, 1, 2, 3):
            grid[3, 3] = forbidden
            # The center stays in row 2, but the robot disk overlaps row 3.
            self.assertTrue(AStar.line_is_free((1, 2.3), (6, 2.3), grid))
            self.assertFalse(planner.motion_is_free((1, 2.3), (6, 2.3), grid))
            self.assertFalse(planner.path_is_free((1, 2.3), [(6, 2.3)], grid))

    def test_rounded_corner_clearance_is_not_square_inflation(self):
        grid = np.zeros((6, 6), dtype=np.int8)
        grid[2, 2] = 1
        planner = AStar(robot_radius=0.2, safety_margin=0.05)
        # sqrt(0.2**2 + 0.2**2) > 0.25: a disk fits outside this corner.
        # Axis-aligned square inflation would incorrectly reject the pose.
        self.assertTrue(planner.motion_is_free((1.3, 1.3), (1.3, 1.3), grid))
        self.assertFalse(planner.motion_is_free((1.34, 1.34), (1.34, 1.34), grid))

    def test_clear_endpoints_do_not_hide_a_collision_mid_segment(self):
        grid = np.zeros((8, 8), dtype=np.int8)
        grid[3, 3] = 1
        planner = AStar(robot_radius=0.2, safety_margin=0.05)
        a, b = (1, 2.3), (6, 2.3)
        self.assertTrue(planner.motion_is_free(a, a, grid))
        self.assertTrue(planner.motion_is_free(b, b, grid))
        self.assertFalse(planner.motion_is_free(a, b, grid))

    def test_one_cell_passage_accepts_small_disk_and_rejects_large_disk(self):
        grid = np.ones((7, 10), dtype=np.int8)
        grid[3, 1:9] = 0
        small = AStar(robot_radius=0.2, safety_margin=0.05)
        large = AStar(robot_radius=0.5, safety_margin=0.)
        route = small.search((1, 3), (8, 3), grid)
        self.assertEqual(len(route), 8)
        self.assertEqual(small.smooth_path((1, 3), route, grid), [(1., 3.), (8., 3.)])
        self.assertEqual(large.search((1, 3), (8, 3), grid), [])

    def test_fractional_endpoint_and_same_cell_alignment_are_preserved(self):
        grid = np.zeros((8, 8), dtype=np.int8)
        planner = AStar(robot_radius=0.2, safety_margin=0.05)
        start, goal = (2.1, 2.2), (2.3, 2.35)
        path = planner.smooth_path(start, planner.search(start, goal, grid), grid)
        np.testing.assert_allclose(path, [start, goal])
        route = planner.search((1, 1), (5.2, 5.1), grid)
        self.assertEqual(route[-1], (5.2, 5.1))
        self.assertTrue(planner.path_is_free((1, 1), route, grid))

    def test_fractional_endpoint_is_rejected_when_only_rounded_center_is_safe(self):
        grid = np.zeros((8, 8), dtype=np.int8)
        grid[3, 3] = 1
        planner = AStar(robot_radius=0.2, safety_margin=0.05)
        self.assertTrue(planner.motion_is_free((3, 2), (3, 2), grid))
        self.assertEqual(planner.search((1, 1), (3, 2.3), grid), [])
        self.assertEqual(planner.search((3, 2.3), (1, 1), grid), [])

    def test_shortcuts_keep_disk_clearance_and_react_to_new_obstacles(self):
        grid = np.zeros((8, 8), dtype=np.int8)
        planner = AStar(robot_radius=0.2, safety_margin=0.05)
        start, goal = (1, 2.3), (6, 2.3)
        grid[3, 3] = -1
        raw = planner.search(start, goal, grid)
        shortened = planner.smooth_path(start, raw, grid)
        self.assertGreater(len(shortened), 2)
        self.assertTrue(planner.path_is_free(start, shortened, grid))
        grid[3, 3] = 0
        self.assertEqual(planner.shortcut_path(start, shortened[1:], grid), [goal])
        grid[3, 3] = 2
        self.assertFalse(planner.path_is_free(start, [goal], grid))

    def test_map_boundary_is_part_of_footprint_safety(self):
        grid = np.zeros((6, 6), dtype=np.int8)
        planner = AStar(robot_radius=0.2, safety_margin=0.05)
        self.assertFalse(planner.motion_is_free((-.3, 2), (2, 2), grid))
        self.assertFalse(planner.motion_is_free((5.3, 2), (5.3, 2), grid))
        self.assertTrue(planner.motion_is_free((0, 2), (5, 2), grid))

    def test_dynamic_replanning_uses_updated_footprint_clearance(self):
        grid = np.zeros((8, 8), dtype=np.int8)
        planner = AStar(robot_radius=.2, safety_margin=.05)
        start, goal = (1, 2.3), (6, 2.3)
        before = planner.smooth_path(start, planner.search_dynamic(start, goal, grid), grid)
        self.assertEqual(before, [start, goal])
        dynamic = np.zeros_like(grid, dtype=bool)
        dynamic[3, 3] = True
        updated = grid.copy()
        updated[dynamic] = 2
        after = planner.search_dynamic(start, goal, grid, dynamic_mask=dynamic)
        self.assertTrue(after)
        self.assertTrue(planner.path_is_free(start, after, updated))
        self.assertFalse(planner.path_is_free(start, before, updated))
        self.assertTrue(np.all(grid == 0))

    def test_inflation_matches_independent_point_to_rectangle_distance(self):
        rng = np.random.default_rng(19)
        grid = np.where(rng.random((11, 12)) < .1, -1, 0).astype(np.int8)
        ys, xs = np.nonzero(grid != 0)
        obstacles = np.column_stack((xs, ys))
        for radius in (0., .25, .5, .7, 1.1, 1.8):
            planner = AStar(robot_radius=radius, safety_margin=0.)
            mask = planner.traversable_mask(grid)
            for y in range(grid.shape[0]):
                for x in range(grid.shape[1]):
                    distances = np.linalg.norm(np.maximum(np.abs(obstacles-[x, y])-.5, 0), axis=1)
                    boundary_clearance = min(x+.5, y+.5, grid.shape[1]-.5-x, grid.shape[0]-.5-y)
                    expected = bool(np.all(distances > radius+1e-10) and boundary_clearance > radius)
                    self.assertEqual(bool(mask[y, x]), expected)
                    if mask[y, x]:
                        for nx, ny in planner.get_neighbors((x, y), grid):
                            self.assertTrue(planner.motion_is_free((x, y), (nx, ny), grid))

    def test_astar_still_minimizes_cardinal_grid_cost(self):
        grid = np.zeros((14, 18), dtype=np.int8)
        grid[1:11, 8] = 1
        grid[10, 8:14] = 1
        planner = AStar(robot_radius=.6, safety_margin=.05)
        start, goal = (2, 2), (15, 2)
        safe = planner.traversable_mask(grid)
        queue = deque([(start, 0)])
        seen = {start}
        bfs_cost = None
        while queue:
            (x, y), cost = queue.popleft()
            if (x, y) == goal:
                bfs_cost = cost
                break
            for nx, ny in ((x-1,y), (x+1,y), (x,y-1), (x,y+1)):
                if 0 <= ny < safe.shape[0] and 0 <= nx < safe.shape[1] and safe[ny,nx] and (nx,ny) not in seen:
                    seen.add((nx, ny))
                    queue.append(((nx, ny), cost+1))
        path = planner.search(start, goal, grid)
        self.assertIsNotNone(bfs_cost)
        self.assertEqual(len(path)-1, bfs_cost)
        self.assertTrue(planner.path_is_free(start, path, grid))

    def test_configuration_validation_and_static_api_compatibility(self):
        for radius, margin in ((-.1, .05), (.2, -.1), (np.nan, 0), (.2, np.inf)):
            with self.assertRaises(ValueError):
                AStar(robot_radius=radius, safety_margin=margin)
        grid = np.zeros((5, 5), dtype=np.int8)
        self.assertTrue(AStar.line_is_free((1, 1), (3, 3), grid))
        self.assertTrue(AStar.line_is_free((1, 1), (3, 3), grid, robot_radius=.2))
        self.assertFalse(AStar(robot_radius=.2).path_is_free((np.nan, 1), [], grid))


if __name__ == '__main__':
    unittest.main()
