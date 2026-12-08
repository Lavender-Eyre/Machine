"""Independent temporal-credit and execution-contract tests for viewpoint RL."""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np

from offline_rl.highlevel_adapter import (
    FEATURE_SPEC, HighLevelSelector, MAX_CANDIDATES, encode_candidates, spatial_shortlist,
)


class ForbiddenTruth:
    """Fail if feature extraction touches an environment or planning object."""
    def __getattribute__(self, name):
        raise AssertionError('Policy feature extraction accessed forbidden truth: ' + name)


class CaptureAgent:
    def __init__(self, action=0):
        self.action = action
        self.observations = []

    def act(self, observation):
        self.observations.append({key: value.copy() for key, value in observation.items()})
        return self.action


def candidate(x, y, gain=9, cost=3):
    return dict(position=(x, y), gain=gain, path_cost=cost,
                risk=.1, revisit=.2, kind='productive')


class OptionCreditTests(unittest.TestCase):
    def policy(self, discount=.5):
        policy = HighLevelSelector(behavior='nearest', discount=discount)
        policy.begin_episode(size=20, start=[2, 2], goal=[17, 17], seed=77)
        return policy

    def select(self, policy, step, point=(4, 4)):
        policy.update_context(step=step, mode='explore', stage=1)
        return policy.select(np.array([2., 2.]), [candidate(*point)],
                             np.zeros((20, 20), dtype=np.int8), None, None, None)

    def finish(self, policy, terminal=True, penalty=0.):
        policy.end_episode(status='goal_reached' if terminal else 'step_limit',
                           terminal=terminal, timeout=not terminal,
                           truncated=not terminal, final_penalty=penalty)

    def test_post_scan_reopen_does_not_take_previous_motor_reward(self):
        policy = self.policy()
        self.select(policy, 0)
        # The next candidate is chosen after scan 1 but BEFORE reward 0 is
        # delivered. Step indices, rather than callback order, own rewards.
        self.select(policy, 1, (6, 6))
        policy.observe_transition(reward=11., step=0)
        policy.observe_transition(reward=3., step=1)
        policy.observe_transition(reward=10., step=2)
        self.finish(policy)
        self.assertEqual([row['duration'] for row in policy.rows], [1, 2])
        np.testing.assert_allclose([row['rewards'] for row in policy.rows], [11., 8.])
        np.testing.assert_allclose([row['discounts'] for row in policy.rows], [.5, .25])
        self.assertEqual([row['terminals'] for row in policy.rows], [False, True])
        np.testing.assert_array_equal(policy.rows[0]['next_context'],
                                      policy.rows[1]['context'])

    def test_same_step_audits_keep_only_final_executed_action(self):
        policy = self.policy()
        self.select(policy, 0, (4, 4))
        self.select(policy, 0, (8, 8))
        policy.observe_transition(reward=7., step=0)
        self.finish(policy)
        self.assertEqual(len(policy.rows), 1)
        self.assertEqual(policy.dropped_zero_duration, 1)
        self.assertEqual(policy.rows[0]['duration'], 1)
        # Relative x feature must identify the second target, not the first.
        self.assertAlmostEqual(float(policy.rows[0]['candidates'][0, 4]), 6/19)
        self.assertEqual(policy.rows[0]['rewards'], 7.)

    def test_goal_navigation_tail_belongs_to_last_viewpoint(self):
        policy = self.policy()
        self.select(policy, 0)
        for step, reward in enumerate([2., -.05, -.05, 10.]):
            policy.observe_transition(reward=reward, step=step,
                                      mode='explore' if step == 0 else 'navigate')
        self.finish(policy)
        self.assertEqual(len(policy.rows), 1)
        row = policy.rows[0]
        self.assertEqual(row['duration'], 4)
        self.assertTrue(row['terminals'])
        self.assertAlmostEqual(row['rewards'], 2.-.025-.0125+1.25)
        self.assertAlmostEqual(row['raw_rewards'], 11.9)
        self.assertFalse(row['next_mask'].any())

    def test_timeout_drops_only_censored_tail_without_fake_terminal(self):
        policy = self.policy()
        self.select(policy, 0)
        policy.observe_transition(reward=2., step=0)
        policy.observe_transition(reward=4., step=1)
        self.select(policy, 2)
        policy.observe_transition(reward=8., step=2)
        self.finish(policy, terminal=False)
        self.assertEqual(len(policy.rows), 1)
        self.assertEqual(policy.dropped_truncated_tail, 1)
        self.assertFalse(policy.rows[0]['terminals'])
        self.assertTrue(policy.rows[0]['next_mask'].any())
        self.assertEqual(policy.rows[0]['rewards'], 4.)
        self.assertEqual(policy.episode_info['raw_return'], 14.)

    def test_terminal_penalty_is_discounted_once_at_last_motor_step(self):
        policy = self.policy()
        self.select(policy, 0)
        policy.observe_transition(reward=2., step=0)
        self.select(policy, 1)
        policy.observe_transition(reward=4., step=1)
        policy.observe_transition(reward=8., step=2)
        self.finish(policy, penalty=-10.)
        np.testing.assert_allclose([row['rewards'] for row in policy.rows], [2., 3.])
        self.assertEqual(policy.episode_info['raw_return'], 4.)

    def test_decision_at_timeout_boundary_is_valid_bootstrap_not_empty_option(self):
        policy = self.policy()
        self.select(policy, 0)
        policy.observe_transition(reward=3., step=0)
        self.select(policy, 1)
        self.finish(policy, terminal=False)
        self.assertEqual(len(policy.rows), 1)
        self.assertEqual(policy.dropped_zero_duration, 1)
        self.assertFalse(policy.rows[0]['terminals'])
        self.assertTrue(policy.rows[0]['next_mask'].any())

    def test_terminal_boundary_speculation_cannot_remove_terminal_flag(self):
        policy = self.policy()
        self.select(policy, 0)
        policy.observe_transition(reward=3., step=0)
        # A terminal observation may have a speculative candidate audit, but
        # there is no physical execution of that newly selected option.
        self.select(policy, 1)
        self.finish(policy)
        self.assertEqual(len(policy.rows), 1)
        self.assertTrue(policy.rows[0]['terminals'])
        self.assertFalse(policy.rows[0]['next_mask'].any())

    def test_reward_order_is_validated(self):
        policy = self.policy()
        with self.assertRaises(ValueError):
            policy.observe_transition(reward=1., step=1)


class CandidateContractTests(unittest.TestCase):
    def test_topology_features_use_real_snapshot_fields(self):
        from topology_graph import CellGraph
        grid = np.ones((20, 20), dtype=np.int8)
        grid[3:17, 9:12] = 0
        grid[3:6, 3:17] = 0
        graph = CellGraph()
        graph.build(grid)
        topology = dict(graph.snapshot, nodes=[p.tolist() for p in graph.nodes],
                        edge_ids=graph.edge_ids)
        observation = encode_candidates([10, 10], [candidate(10, 12)], grid,
            dict(goal=[10, 15], start=[10, 10], topology=topology), np.zeros(2))
        for feature, field in [('topology_junctions', 'junction_count'),
                               ('topology_endpoints', 'endpoint_count')]:
            self.assertGreater(topology[field], 0)
            index = FEATURE_SPEC['context'].index(feature)
            self.assertAlmostEqual(float(observation['context'][index]), topology[field]/40.)

    def test_features_cannot_read_simulator_sensor_or_planner(self):
        policy = HighLevelSelector(behavior='nearest')
        policy.begin_episode(size=20, start=[2, 2], goal=[17, 17], seed=1)
        policy.update_context(true_map=ForbiddenTruth(), env=ForbiddenTruth())
        selected = policy.select([2, 2], [candidate(4, 4)],
                                 np.zeros((20, 20), dtype=np.int8),
                                 ForbiddenTruth(), ForbiddenTruth(), ForbiddenTruth())
        self.assertEqual(selected, 0)
        self.assertEqual(policy.events[0]['observation']['context'][0], 1.)

    def test_behavior_and_model_receive_identical_shortlist_and_features(self):
        grid = np.zeros((20, 20), dtype=np.int8)
        grid[15:, 15:] = -1
        candidates = [candidate(x, y, gain=x+y, cost=abs(x-2)+abs(y-2))
                      for x in range(3, 14) for y in range(3, 14)]
        agent = CaptureAgent(action=7)
        behavior = HighLevelSelector(behavior='gain')
        learned = HighLevelSelector(agent=agent)
        for policy in (behavior, learned):
            policy.begin_episode(size=20, start=[2, 2], goal=[17, 17], seed=77)
            policy.update_context(step=3, stage=2, mode='explore')
            policy.select(np.array([2., 2.]), candidates, grid, None, None, None)
        self.assertEqual(behavior.events[0]['candidate_positions'],
                         learned.events[0]['candidate_positions'])
        self.assertEqual(behavior.events[0]['candidate_count'], MAX_CANDIDATES)
        for key in ('context', 'candidates', 'mask'):
            np.testing.assert_array_equal(behavior.events[0]['observation'][key],
                                          agent.observations[0][key])
        self.assertFalse(learned.model_metadata['heuristic_choice_fallback'])

    def test_shortlist_is_invariant_to_source_order(self):
        candidates = [candidate(x, y) for x in range(2, 12) for y in range(2, 12)]
        robot = np.array([2., 2.])
        expected = [candidates[i]['position'] for i in spatial_shortlist(candidates, robot)]
        shuffled = list(candidates)
        np.random.default_rng(1).shuffle(shuffled)
        actual = [shuffled[i]['position'] for i in spatial_shortlist(shuffled, robot)]
        self.assertEqual(expected, actual)
        self.assertIn((2, 2), actual)
        self.assertIn((11, 11), actual)

    def test_model_cannot_select_padded_candidate(self):
        policy = HighLevelSelector(agent=CaptureAgent(action=31))
        policy.begin_episode(size=20, start=[2, 2], goal=[17, 17], seed=77)
        with self.assertRaises(ValueError):
            policy.select([2, 2], [candidate(4, 4)], np.zeros((20, 20)), None, None, None)
        self.assertEqual(len(policy.events), 0)


class DemoHookTests(unittest.TestCase):
    def test_reopen_events_and_saved_option_rewards_match_motor_data(self):
        import demo
        from frontier import FrontierDetector

        class InitiallyEmptyAudit(FrontierDetector):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.calls = 0

            def select_viewpoint(self, *args, **kwargs):
                self.calls += 1
                if self.calls <= 2:
                    self.best_path = []
                    self.deferred_count = self.max_gain = 0
                    self.selection_exhaustive = kwargs.get('exhaustive', False)
                    return None
                return super().select_viewpoint(*args, **kwargs)

        np.random.seed(7)
        env = demo.Maze2D(size=32, dynamic=False, dynamic_walls=False, num_dynamic=0)
        env.map[:] = 1
        env.map[2:-2, 2:-2] = 0
        env.start, env.goal = np.array([10., 10.]), np.array([12., 10.])
        policy = HighLevelSelector(behavior='nearest', discount=.99)
        with patch.object(demo, 'Maze2D', return_value=env), \
                patch.object(demo, 'FrontierDetector', InitiallyEmptyAudit), \
                contextlib.redirect_stdout(io.StringIO()):
            status, _, dataset = demo.run(size=32, seed=7, render=False,
                manual_goal=False, output=None, benchmark=False, detail_scan=False,
                max_steps=500, complete_coverage=True, residual_cell_limit=0,
                decision_policy=policy)
        self.assertEqual(status, 'goal_reached')
        self.assertGreaterEqual(dataset.metrics['exploration_reopens'], 1)
        reopen_steps = [i + 1 for i, row in enumerate(dataset.data)
                        if row['mode'] == 'navigate' and row['next_mode'] == 'explore']
        self.assertTrue(reopen_steps)
        event_steps = {event['step'] for event in policy.events}
        self.assertTrue(set(reopen_steps).issubset(event_steps))
        for option in policy.rows:
            expected = sum(policy.discount**j * row['reward'] for j, row in
                           enumerate(dataset.data[option['step']:option['end_step']]))
            self.assertAlmostEqual(option['rewards'], expected, places=6)
        self.assertTrue(policy.rows[-1]['terminals'])
        self.assertEqual(policy.rows[-1]['end_step'], len(dataset.data))
        self.assertEqual(dataset.metrics['motion_rejections'], 0)


if __name__ == '__main__':
    unittest.main()
