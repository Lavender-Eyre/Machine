"""High-level action selection cannot bypass the shared A* controller."""
import contextlib
import io
import unittest

import numpy as np

from astar import AStar
from comparison_policy import rank_candidates
from frontier import FrontierDetector
from tests.test_comparison_policy import GeometryOnly, RecordingAStar


class RecordingSelector:
    name = 'test_view_selector'
    model_metadata = {'kind': 'test'}

    def __init__(self):
        self.events, self.transitions = [], []
        self.context = None

    def begin_episode(self, **kwargs):
        self.begin = kwargs

    def update_context(self, **kwargs):
        self.context = kwargs

    def select(self, robot_pos, candidates, grid, sensor, detector, astar):
        self.candidates = candidates
        self.events.append(dict(self.context or {}))
        # Deliberately choose in original generation order, without ranking.
        self.chosen = len(candidates) - 1
        return self.chosen

    def observe_transition(self, **kwargs):
        self.transitions.append(kwargs)

    def end_episode(self, **kwargs):
        self.end = kwargs


class HighLevelHookTests(unittest.TestCase):
    def setUp(self):
        self.grid = np.full((18, 20), -1, np.int8)
        self.grid[2:15, 2:16] = 0
        self.start = (5, 5)

    def select(self, selector, astar=None):
        detector = FrontierDetector(policy='balanced')
        detector.decision_policy = selector
        astar = astar or RecordingAStar()
        target = detector.select_viewpoint(self.start, detector.detect(self.grid),
                                           self.grid, GeometryOnly(), astar)
        return detector, astar, target

    def test_actor_selects_original_index_and_only_selected_route_executes(self):
        selector = RecordingSelector()
        detector, astar, target = self.select(selector)
        self.assertGreater(len(selector.candidates), 1)
        selected = selector.candidates[selector.chosen]
        np.testing.assert_array_equal(target, selected['position'])
        self.assertEqual(astar.smoothing_requests, 1)
        self.assertEqual(detector.best_path, selected['path'])
        self.assertFalse(detector.selection_diagnostics['heuristic_motion_fallback'])
        self.assertEqual(len(detector.last_policy_candidates), len(selector.candidates))

    def test_unsafe_actor_choice_has_no_heuristic_fallback(self):
        class RejectShortcut(RecordingAStar):
            def smooth_path(self, start, path, grid):
                self.smoothing_requests += 1
                return []

        selector = RecordingSelector()
        detector, astar, target = self.select(selector, RejectShortcut())
        self.assertIsNone(target)
        self.assertEqual(astar.smoothing_requests, 1)
        self.assertEqual(detector.best_path, [])
        self.assertIn(selector.candidates[selector.chosen]['position'], detector.failed)

    def test_invalid_actor_indices_raise_instead_of_silently_ranking(self):
        for invalid in (None, True, 1.5, -1, 999999):
            class InvalidSelector(RecordingSelector):
                def select(self, **kwargs):
                    return invalid

            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.select(InvalidSelector())

    def test_absent_callback_preserves_heuristic_ranking(self):
        detector, _, target = self.select(None)
        ranked = rank_candidates(detector.last_policy_candidates,
                                 'balanced', detector.policy_config)
        np.testing.assert_array_equal(target, ranked[0]['position'])

    def test_demo_records_physical_step_rewards_and_timeout(self):
        from demo import run
        selector = RecordingSelector()
        with contextlib.redirect_stdout(io.StringIO()):
            status, _, dataset = run(size=40, max_steps=4, seed=1000,
                render=False, output=None, benchmark=False, manual_goal=False,
                detail_scan=False, complete_coverage=True, residual_cell_limit=0,
                decision_policy=selector)
        self.assertEqual(status, 'step_limit')
        self.assertEqual(selector.begin['size'], 40)
        self.assertEqual(selector.begin['seed'], 1000)
        self.assertGreater(len(selector.events), 0)
        self.assertEqual(selector.events[0]['step'], 0)
        self.assertTrue(all(event['step'] <= len(dataset.data) for event in selector.events))
        self.assertEqual(len(selector.transitions), len(dataset.data))
        for step, (observed, row) in enumerate(zip(selector.transitions, dataset.data)):
            self.assertEqual(observed['step'], step)
            self.assertEqual(observed['reward'], row['reward'])
            self.assertEqual(observed['mode'], row['mode'])
            self.assertEqual(observed['next_mode'], row['next_mode'])
        self.assertFalse(selector.end['terminal'])
        self.assertTrue(selector.end['timeout'])
        self.assertTrue(selector.end['truncated'])
        self.assertEqual(dataset.metadata['behavior_policy'], selector.name)
        self.assertEqual(dataset.metrics['exploration_policy'], 'balanced')
        self.assertEqual(dataset.metrics['model_metadata'], selector.model_metadata)

    def test_hook_emulating_balanced_preserves_complete_navigation_episode(self):
        from demo import run

        class BalancedSelector(RecordingSelector):
            def select(self, robot_pos, candidates, grid, sensor, detector, astar):
                super().select(robot_pos, candidates, grid, sensor, detector, astar)
                selected = rank_candidates(candidates, 'balanced', detector.policy_config)[0]
                return next(index for index, row in enumerate(candidates) if row is selected)

        settings = dict(size=40, max_steps=1500, seed=1000, render=False,
            output=None, benchmark=False, manual_goal=False, detail_scan=False,
            complete_coverage=True, residual_cell_limit=0, exploration_policy='balanced')
        selector = BalancedSelector()
        with contextlib.redirect_stdout(io.StringIO()):
            reference_status, reference_coverage, reference = run(**settings)
            status, coverage, dataset = run(**settings, decision_policy=selector)
        self.assertEqual(status, 'goal_reached')
        self.assertEqual(status, reference_status)
        self.assertEqual(coverage, reference_coverage)
        self.assertEqual(len(dataset.data), len(reference.data))
        self.assertEqual(dataset.metrics['total_path_length'], reference.metrics['total_path_length'])
        for row, expected in zip(dataset.data, reference.data):
            np.testing.assert_array_equal(row['action'], expected['action'])
            self.assertEqual(row['reward'], expected['reward'])
        self.assertTrue(selector.end['terminal'])
        self.assertFalse(selector.end['timeout'])
        self.assertEqual(selector.end['final_penalty'], 0.)
        self.assertAlmostEqual(sum(item['reward'] for item in selector.transitions),
                               sum(item['reward'] for item in dataset.data))


if __name__ == '__main__':
    unittest.main(verbosity=2)
