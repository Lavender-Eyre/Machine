"""Invalid goals must not interrupt discovery of the reachable main regions."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import demo
from astar import AStar
from frontier import FrontierDetector


class InvalidGoalExplorationTests(unittest.TestCase):
    @staticmethod
    def room(separated=False):
        np.random.seed(7)
        env = demo.Maze2D(size=32)
        env.map[:] = 1
        env.map[2:-2, 2:-2] = 0
        env.start = np.array([3., 3.])
        if separated:
            env.map[:, 16] = 1
            env.goal = np.array([26., 26.])
        else:
            # Observed during the initial scan, before any action. Most of
            # this room is outside that scan and still needs exploration.
            env.goal = np.array([3., 1.])
        return env

    def simulate(self, env, **kwargs):
        anchors = []

        class RecordingDetector(FrontierDetector):
            def select_viewpoint(self, *args, **options):
                goal = options.get('goal')
                anchors.append(None if goal is None else np.asarray(goal).copy())
                return super().select_viewpoint(*args, **options)

        with patch.object(demo, 'Maze2D', return_value=env), \
                patch.object(demo, 'FrontierDetector', RecordingDetector), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            result = demo.run(render=False, manual_goal=False, output=None,
                              benchmark=False, **kwargs)
        return result, anchors, log.getvalue()

    def assert_safe_home(self, env, dataset):
        self.assertTrue(dataset.data)
        np.testing.assert_allclose(dataset.data[-1]['next_state'][:2],
                                   env.start, rtol=0, atol=1e-5)
        astar = AStar()
        for transition in dataset.data:
            before, after = transition['state'], transition['next_state']
            belief = before[11:].reshape(env.map.shape)
            self.assertTrue(astar.line_is_free(before[:2], after[:2], belief))
            self.assertTrue(astar.line_is_free(before[:2], after[:2], env.map))

    def test_early_observed_wall_does_not_abandon_far_room(self):
        env = self.room()
        (status, _, dataset), anchors, log = self.simulate(env, max_steps=500)
        self.assertEqual(status, 'returned_to_start')
        self.assertEqual(dataset.metrics['return_reason'], 'goal_observed_as_obstacle')
        self.assert_safe_home(env, dataset)
        initial = dataset.data[0]['state'][11:].reshape(env.map.shape)
        final = dataset.data[-1]['next_state'][11:].reshape(env.map.shape)
        self.assertEqual(initial[1, 3], 1)
        self.assertEqual(initial[24, 24], -1)
        self.assertEqual(final[24, 24], 0)
        self.assertGreater(np.mean(final[env.map == 0] == 0), .95)
        self.assertGreater(dataset.metrics['total_path_length'], 24.)
        self.assertNotIn('Navigating to goal:', log)
        # A confirmed invalid goal becomes a return mission's terminal
        # anchor, without prematurely replacing exploration by that mission.
        self.assertTrue(anchors)
        for anchor in anchors:
            np.testing.assert_array_equal(anchor, env.start)

    def test_opt_in_immediate_return_preserves_previous_behavior(self):
        env = self.room()
        (status, _, dataset), anchors, _ = self.simulate(
            env, max_steps=500, return_on_invalid_goal=True)
        self.assertEqual(status, 'returned_to_start')
        self.assert_safe_home(env, dataset)
        self.assertAlmostEqual(dataset.metrics['total_path_length'], 0.)
        self.assertFalse(anchors)
        final = dataset.data[-1]['next_state'][11:].reshape(env.map.shape)
        self.assertEqual(final[24, 24], -1)

    def test_budget_expiry_reserves_steps_for_return(self):
        env = self.room()
        budget = 5
        (status, _, dataset), _, _ = self.simulate(env, max_steps=budget)
        self.assertEqual(status, 'returned_to_start')
        self.assert_safe_home(env, dataset)
        self.assertGreater(len(dataset.data), budget)
        self.assertGreater(dataset.metrics['total_path_length'], 0.)
        self.assertEqual(dataset.metrics['completion_reason'],
                         'exploration_step_limit_before_return')
        final = dataset.data[-1]['next_state'][11:].reshape(env.map.shape)
        self.assertEqual(final[24, 24], -1)

    def test_observed_separator_still_allows_reachable_side_exploration(self):
        env = self.room(separated=True)
        (status, _, dataset), anchors, log = self.simulate(env, max_steps=500)
        self.assertEqual(status, 'returned_to_start')
        self.assertEqual(dataset.metrics['return_reason'],
                         'goal_separated_by_observed_obstacles')
        self.assert_safe_home(env, dataset)
        final = dataset.data[-1]['next_state'][11:].reshape(env.map.shape)
        self.assertEqual(final[26, 26], -1)  # unseen is never reclassified as wall
        self.assertEqual(final[26, 10], 0)   # far part of reachable side explored
        self.assertTrue(all(row['next_state'][0] < 16 for row in dataset.data))
        self.assertNotIn('Navigating to goal:', log)
        self.assertTrue(anchors)
        np.testing.assert_array_equal(anchors[-1], env.start)


if __name__ == '__main__':
    unittest.main(verbosity=2)
