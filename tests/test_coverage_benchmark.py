"""Independent sensor, coverage, optimality and integration regressions."""
import contextlib
import heapq
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import numpy as np

# Unchanged runtime modules (Robot, Dataset, State) come from the project.
from coverage_benchmark import CoverageBenchmark, print_benchmark
from maze_env import Maze2D
from sensor import RaySensor


def environment(grid, start, goal):
    env = Maze2D.__new__(Maze2D)
    env.map = np.asarray(grid, dtype=np.int8).copy()
    env.size = len(grid)
    env.start, env.goal = np.asarray(start, float), np.asarray(goal, float)
    env.dynamic_obstacles, env.dynamic_walls, env.path_history = [], [], []
    env.time = 0
    env.goal_path_distance = None
    return env


def benchmark(env, radius=12, rays=32):
    sensor = RaySensor(env, range=radius, num_rays=rays)
    return CoverageBenchmark(env.map, env.start, env.goal, sensor.range, sensor.directions), sensor


def brute_force(env, radius, rays):
    """Unpruned Dijkstra with real sensor calls, independently of evaluator."""
    cells = [tuple(p) for p in np.argwhere(env.map == 0)[:, ::-1]]
    ids = {p: i for i, p in enumerate(cells)}
    sensor = RaySensor(env, range=radius, num_rays=rays)
    visibility = {p: sum(1 << ids[(x, y)] for x, y, value in sensor.scan(p)
                         if value == 0 and (x, y) in ids) for p in cells}
    start, goal = tuple(env.start), tuple(env.goal)
    initial = (start, visibility[start])
    queue, costs = [(0., initial)], {initial: 0.}
    while queue:
        cost, state = heapq.heappop(queue)
        if cost != costs[state]:
            continue
        p, bits = state
        if p == goal and bits == (1 << len(cells))-1:
            return cost
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                q = (p[0]+dx, p[1]+dy)
                if q not in ids or not (dx or dy):
                    continue
                if dx and dy and ((p[0]+dx, p[1]) not in ids or (p[0], p[1]+dy) not in ids):
                    continue
                nxt = q, bits | visibility[q]
                new = cost+np.hypot(dx, dy)
                if new < costs.get(nxt, float('inf')):
                    costs[nxt] = new
                    heapq.heappush(queue, (new, nxt))


class CoverageTests(unittest.TestCase):
    def test_sensor_matches_actual_raycasts_and_wall_occlusion(self):
        grid = np.ones((12, 12), np.int8)
        grid[1:11, 1:11] = 0
        grid[3:9, 6] = 1
        env = environment(grid, (2, 2), (9, 9))
        for radius in (0, 1, 5, 12):
            calc, sensor = benchmark(env, radius)
            calc._prepare(calc._component())
            for p in ((2, 2), (1, 1), (9, 9), (4.5, 5.1), (9.1, 2.8)):
                expected = 0
                for x, y, value in sensor.scan(p):
                    if value == 0 and calc.ids[y, x] >= 0:
                        expected |= 1 << int(calc.ids[y, x])
                self.assertEqual(calc.scan_bits(p), expected, (radius, p))
        calc, _ = benchmark(env, 12, 4)
        calc._prepare(calc._component())
        self.assertFalse(calc.scan_bits((4, 5)) & (1 << int(calc.ids[5, 8])))

    def test_exact_grid_search_matches_independent_full_coverage_solution(self):
        grid = np.ones((7, 7), np.int8)
        grid[3, 1:6] = 0
        grid[1:4, 3] = 0
        env = environment(grid, (1, 3), (5, 3))
        for radius in (0, 1):
            calc, _ = benchmark(env, radius, 4)
            result = calc.calculate(10., grid, True, 5.)
            expected = brute_force(env, radius, 4)
            self.assertAlmostEqual(result['grid_model_optimum'], expected)
            self.assertGreater(expected, 4.)  # direct start-goal path misses branch
            self.assertEqual(result['reference_coverage'], 1.)
            self.assertEqual(result['reference_route'][0], [1., 3.])
            self.assertEqual(result['reference_route'][-1], [5., 3.])

    def test_open_room_can_prove_optimum_and_ratio(self):
        grid = np.ones((7, 7), np.int8)
        grid[1:6, 1:6] = 0
        env = environment(grid, (1, 1), (5, 5))
        calc, _ = benchmark(env)
        result = calc.calculate(8., grid, True)
        self.assertEqual(result['status'], 'optimal_proven')
        self.assertAlmostEqual(result['optimal_path_length'], np.sqrt(32))
        self.assertAlmostEqual(result['actual_to_optimal_ratio'], np.sqrt(2))
        np.testing.assert_allclose(result['actual_to_optimal_ratio_bounds'], [np.sqrt(2), np.sqrt(2)])

    def test_unreachable_goal_has_no_fabricated_ratio(self):
        grid = np.ones((8, 8), np.int8)
        grid[1:4, 1:4] = 0
        grid[5:7, 5:7] = 0
        for goal in ((5, 5), (4, 4), (20, 20)):
            env = environment(grid, (2, 2), goal)
            calc, _ = benchmark(env)
            result = calc.calculate(10., grid, False)
            self.assertEqual(result['status'], 'goal_unreachable')
            self.assertIsNone(result['reference_path_length'])
            self.assertIsNone(result['actual_to_reference_ratio'])
            self.assertEqual(result['required_free_cells'], 9)

    def test_zero_length_is_not_division_by_zero(self):
        grid = np.ones((3, 3), np.int8)
        grid[1, 1] = 0
        env = environment(grid, (1, 1), (1, 1))
        calc, _ = benchmark(env)
        result = calc.calculate(0., grid, True)
        self.assertEqual(result['optimal_path_length'], 0.)
        self.assertIsNone(result['actual_to_reference_ratio'])
        with contextlib.redirect_stdout(io.StringIO()) as log:
            print_benchmark(result)
        self.assertIn('zero-length', log.getvalue())

    def test_incomplete_actual_task_is_not_efficiency_score(self):
        grid = np.ones((7, 7), np.int8)
        grid[1:6, 1:6] = 0
        env = environment(grid, (1, 1), (5, 5))
        belief = grid.copy()
        belief[2, 3] = -1
        calc, _ = benchmark(env)
        for observed, reached in ((belief, True), (grid, False)):
            result = calc.calculate(8., observed, reached)
            self.assertFalse(result['comparable'])
            self.assertIsNone(result['actual_to_optimal_ratio'])
            self.assertIsNone(result['actual_to_optimal_ratio_bounds'])
            with contextlib.redirect_stdout(io.StringIO()) as log:
                print_benchmark(result)
            self.assertIn('INCOMPLETE actual task', log.getvalue())

    def test_limited_search_has_valid_bounds_and_no_false_optimality(self):
        grid = np.ones((8, 8), np.int8)
        grid[1:7, 1:7] = 0
        grid[3:6, 4] = 1
        env = environment(grid, (1, 1), (6, 6))
        calc, _ = benchmark(env, 1, 4)
        before = grid.copy()
        result = calc.calculate(100., grid, True, 0.)
        self.assertEqual(result['grid_search_status'], 'search_limit')
        self.assertIsNone(result['grid_model_optimum'])
        self.assertIsNone(result['optimal_path_length'])
        self.assertLessEqual(result['continuous_lower_bound'], result['reference_path_length'])
        self.assertLessEqual(result['grid_model_lower_bound'], result['grid_model_upper_bound'])
        np.testing.assert_array_equal(grid, before)
        route = result['reference_route']
        observed = 0
        for p in route:
            observed |= calc.scan_bits(p)
        self.assertEqual(observed, calc.full)
        self.assertTrue(calc.astar.path_is_free(route[0], route[1:], grid))

    def test_demo_evaluation_preserves_movement_and_dataset(self):
        import demo
        grid = np.ones((12, 12), np.int8)
        grid[1:11, 1:11] = 0
        outputs = []
        for enabled in (False, True):
            env = environment(grid, (2, 2), (9, 9))
            with patch.object(demo, 'Maze2D', return_value=env), contextlib.redirect_stdout(io.StringIO()) as log:
                result = demo.run(size=12, render=False, output=None, seed=7,
                                  benchmark=enabled, benchmark_seconds=.1)
            outputs.append((result, log.getvalue()))
        (status, _, data), log = outputs[1]
        self.assertEqual(status, 'goal_reached')
        self.assertTrue(data.metrics['coverage_benchmark']['comparable'])
        self.assertIn('Actual / reference path length:', log)
        before = outputs[0][0][2]
        self.assertEqual(len(before.data), len(data.data))
        for old, new in zip(before.data, data.data):
            for key in old:
                if key == 'episode_id':
                    self.assertNotEqual(old[key], new[key])
                elif isinstance(old[key], dict):
                    self.assertEqual(old[key], new[key])
                else:
                    np.testing.assert_array_equal(old[key], new[key])
        self.assertEqual(before.metrics['total_path_length'], data.metrics['total_path_length'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
