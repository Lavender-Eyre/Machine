"""Controlled comparisons, belief-only visibility, and finite history."""
import unittest
import numpy as np
from astar import AStar
from comparison_policy import PolicyConfig, rank_candidates, _route_features
from frontier import FrontierDetector
from sensor import RaySensor


class GeometryOnly:
    range = 8
    directions = RaySensor(None, range=8).directions

    @property
    def env(self):
        raise AssertionError('policy read the true environment')

    def scan(self, *args):
        raise AssertionError('predicted gain invoked the real sensor')


class RecordingAStar(AStar):
    def __init__(self):
        super().__init__()
        self.requests = []
        self.smoothing_requests = 0

    def search(self, start, goal, grid):
        self.requests.append(tuple(goal))
        return super().search(start, goal, grid)

    def smooth_path(self, start, path, grid):
        self.smoothing_requests += 1
        return super().smooth_path(start, path, grid)


class ComparisonPolicyTests(unittest.TestCase):
    def test_identical_candidates_and_routes_for_all_three_policies(self):
        grid = np.ones((25, 27), np.int8)
        grid[2:23, 2:25] = -1
        grid[4:20, 3:19] = 0
        grid[6:16, 11] = 1
        before = grid.copy()
        candidate_sets, requests = [], []
        for policy in ('nearest', 'gain', 'balanced'):
            detector, astar = FrontierDetector(policy=policy), RecordingAStar()
            target = detector.select_viewpoint((5., 7.), detector.detect(grid), grid,
                                               GeometryOnly(), astar)
            self.assertIsNotNone(target)
            rows = detector.last_policy_candidates
            self.assertGreater(len(rows), 1)
            self.assertEqual(astar.smoothing_requests, 1)
            candidate_sets.append({row['position']: (row['gain'], row['path_cost'],
                                                     row['risk'], row['revisit']) for row in rows})
            requests.append(list(astar.requests))
            self.assertTrue(all(point in astar.requests for point in candidate_sets[-1]))
            for point in candidate_sets[-1]:
                self.assertTrue(astar.search((5., 7.), point, grid))
            self.assertTrue(all(grid[y, x] == 0 for x, y in detector.best_path))
            self.assertEqual(detector.selection_diagnostics['policy'], policy)
            np.testing.assert_array_equal(grid, before)
        self.assertEqual(candidate_sets[0], candidate_sets[1])
        self.assertEqual(candidate_sets[1], candidate_sets[2])
        self.assertEqual(requests[0], requests[1])
        self.assertEqual(requests[1], requests[2])

    def test_objectives_and_fixed_normalization(self):
        rows = [dict(position=(1, 1), gain=30, path_cost=2, risk=.8, revisit=1.),
                dict(position=(2, 2), gain=50, path_cost=30, risk=.2, revisit=.1),
                dict(position=(3, 3), gain=40, path_cost=8, risk=.1, revisit=0.)]
        config = PolicyConfig((1., .5, .5, .5), (50., 20., 1., 1.))
        self.assertEqual(rank_candidates([dict(row) for row in rows], 'nearest', config)[0]['position'], (1, 1))
        self.assertEqual(rank_candidates([dict(row) for row in rows], 'gain', config)[0]['position'], (2, 2))
        balanced = rank_candidates([dict(row) for row in rows], 'balanced', config)
        self.assertEqual(balanced[0]['position'], (3, 3))
        self.assertAlmostEqual(balanced[0]['score'], .8-.5*.4-.5*.1)
        # The scales do not depend on the current candidate min/max.
        config_score = config.score(40, 8, .1, 0.)
        rows.append(dict(position=(4, 4), gain=1000, path_cost=1000, risk=1., revisit=1.))
        again = rank_candidates(rows, 'balanced', config)
        self.assertAlmostEqual(next(r['score'] for r in again if r['position'] == (3, 3)), config_score)

    def test_history_expires_without_changing_default_tour_memory(self):
        detector = FrontierDetector(policy='balanced', history_window=3)
        for point in ((1, 1), (1, 1), (2, 1)):
            detector.record_motion(point)
        self.assertEqual(detector.recent_cells[(1, 1)], 2)
        detector.record_motion((3, 1))
        self.assertEqual(detector.recent_cells[(1, 1)], 1)
        detector.record_motion((4, 1))
        self.assertNotIn((1, 1), detector.recent_cells)
        self.assertEqual(detector.visited_cells[(1, 1)], 2)
        self.assertEqual(sum(detector.recent_cells.values()), 3)

    def test_ray_prediction_respects_known_wall_occlusion(self):
        grid = np.zeros((13, 15), np.int8)
        grid[:, 7] = 1
        grid[:, 8:] = -1
        for policy in ('nearest', 'gain', 'balanced'):
            detector = FrontierDetector(policy=policy)
            self.assertEqual(detector.information_gain((4, 6), grid, GeometryOnly()), 0)
            opened = grid.copy()
            opened[6, 7] = 0
            self.assertGreater(detector.information_gain((4, 6), opened, GeometryOnly()), 0)

    def test_unreachable_free_island_is_removed_by_astar(self):
        grid = np.ones((15, 25), np.int8)
        grid[2:13, 2:23] = -1
        grid[3:12, 2:10] = 0
        grid[3:12, 15:23] = 0
        for policy in ('nearest', 'gain', 'balanced'):
            detector = FrontierDetector(policy=policy, residual_cell_limit=0)
            detector.select_viewpoint((4, 6), detector.detect(grid), grid, GeometryOnly(),
                                      AStar(), exhaustive=True, allow_low_gain=True)
            self.assertTrue(detector.last_policy_candidates)
            self.assertTrue(all(row['position'][0] < 10 for row in detector.last_policy_candidates))
            self.assertGreater(detector.selection_diagnostics['astar_unreachable'], 0)

    def test_residue_skipped_but_large_region_narrow_entry_preserved(self):
        grid = np.ones((19, 45), np.int8)
        grid[9, 1:35] = 0
        grid[9, 35] = -1
        for policy in ('nearest', 'gain', 'balanced'):
            detector = FrontierDetector(policy=policy)
            self.assertIsNone(detector.select_viewpoint((1, 9), detector.detect(grid), grid,
                                                        GeometryOnly(), AStar(), exhaustive=True))
            self.assertTrue(detector.ignored_only)
            wider = grid.copy()
            wider[3:16, 35:43] = -1
            self.assertIsNotNone(detector.select_viewpoint((1, 9), detector.detect(wider), wider,
                                                           GeometryOnly(), AStar(), exhaustive=True))
            self.assertFalse(detector.is_residual_target(detector.planned_views[0], wider, GeometryOnly()))

    def test_risk_includes_route_and_revisit_uses_counts(self):
        clearance = np.full((12, 12), 4.)
        start, target = (2, 5), (9, 5)
        route = [start, target]
        risk, revisit = _route_features(target, start, route, clearance, {})
        self.assertEqual((risk, revisit), (0., 0.))
        clearance[5, 5:7] = .5
        risk, revisit = _route_features(target, start, route, clearance, {(5, 5): 3})
        self.assertGreater(risk, 0.)
        self.assertGreater(revisit, 0.)
        self.assertLessEqual(revisit, 1.)

    def test_fractional_same_cell_has_valid_motion(self):
        grid = np.ones((7, 7), np.int8)
        grid[3, 3] = 0
        grid[3, 4] = -1
        for policy in ('nearest', 'gain', 'balanced'):
            detector = FrontierDetector(policy=policy)
            target = detector.select_viewpoint((3.2, 3.2), detector.detect(grid), grid,
                                               GeometryOnly(), AStar(), exhaustive=True,
                                               allow_low_gain=True)
            np.testing.assert_array_equal(target, (3, 3))
            self.assertGreater(detector.last_candidates[0]['path_cost'], 0.)

    def test_invalid_config_rejected(self):
        with self.assertRaises(ValueError):
            PolicyConfig(scales=(0., 1., 1., 1.))
        with self.assertRaises(ValueError):
            FrontierDetector(policy='balanced', policy_weights=(1., -1., 1., 1.))

    def test_selected_unsafe_shortcut_is_rejected_before_returning_target(self):
        class RejectFirstShortcut(RecordingAStar):
            def smooth_path(self, start, path, grid):
                self.smoothing_requests += 1
                if self.smoothing_requests == 1:
                    return []
                return AStar.smooth_path(self, start, path, grid)

        grid = np.full((18, 20), -1, np.int8)
        grid[2:15, 2:16] = 0
        detector, astar = FrontierDetector(policy='nearest'), RejectFirstShortcut()
        target = detector.select_viewpoint((5, 5), detector.detect(grid), grid,
                                           GeometryOnly(), astar)
        self.assertIsNotNone(target)
        self.assertEqual(astar.smoothing_requests, 2)
        self.assertEqual(detector.selection_diagnostics['unsafe_motion'], 1)
        self.assertIn(detector.last_policy_candidates[0]['position'], detector.failed)
        self.assertNotEqual(tuple(target), detector.last_policy_candidates[0]['position'])


if __name__ == '__main__':
    unittest.main(verbosity=2)
