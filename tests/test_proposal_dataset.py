"""Training metadata, truncation and online state timing contracts."""
import contextlib
import io
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import demo
from dataset import OfflineDataset, split_for_seed
from astar import AStar


class DatasetContractTests(unittest.TestCase):
    def test_copy_and_action_time_stage(self):
        data = OfflineDataset(42, 'balanced')
        state, action = np.array([1.,2.,.5,1.]), np.array([.1,0.])
        data.add(state, action, 3., state+1, 1)
        state[:] = 0
        action[:] = 0
        np.testing.assert_array_equal(data.data[0]['state'], [1.,2.,.5,1.])
        self.assertEqual(data.data[0]['stage'], 1)
        self.assertEqual(data.data[0]['map_seed'], 42)
        self.assertGreater(np.linalg.norm(data.data[0]['action']), 0)

    def test_timeout_is_not_terminal_success(self):
        data = OfflineDataset(42, 'tour')
        data.add([0], [0,0], 0, [0], 0)
        data.finalize('step_limit', 'budget')
        self.assertTrue(data.data[-1]['timeout'])
        self.assertTrue(data.data[-1]['truncated'])
        self.assertFalse(data.data[-1]['terminal'])

    def test_failure_penalty_exactly_once_and_backward_compatible_save(self):
        data = OfflineDataset(42, 'tour')
        data.add([0], [0,0], 5, [1], 1)
        data.finalize('returned_to_start', 'goal_observed_as_obstacle', -10)
        data.finalize('returned_to_start', 'goal_observed_as_obstacle', -10)
        data.metrics['path_length'] = 3.0
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)/'run.pkl'
            data.save(output)
            with output.open('rb') as stream:
                rows = pickle.load(stream)
            metadata = json.loads(output.with_suffix('.metadata.json').read_text())
        self.assertIsInstance(rows, list)
        self.assertEqual(rows[-1]['reward'], -5)
        self.assertTrue(rows[-1]['terminal'])
        self.assertFalse(rows[-1]['timeout'])
        self.assertEqual(metadata['metrics']['path_length'], 3.)
        self.assertEqual(metadata['failure_reason'], 'goal_observed_as_obstacle')

    def test_whole_seed_has_same_split_for_all_policies_and_episodes(self):
        for seed in range(50):
            a, b = OfflineDataset(seed, 'nearest'), OfflineDataset(seed, 'balanced')
            self.assertEqual(a.metadata['split'], b.metadata['split'])
            self.assertEqual(a.metadata['split'], split_for_seed(seed))
            self.assertNotEqual(a.metadata['episode_id'], b.metadata['episode_id'])

    def test_demo_records_budget_and_complete_episode_with_disk_safety(self):
        def room():
            np.random.seed(7)
            env = demo.Maze2D(size=32, dynamic=False, dynamic_walls=False, num_dynamic=0)
            env.map[:] = 1
            env.map[2:-2,2:-2] = 0
            env.start, env.goal = np.array([3.,3.]), np.array([27.,27.])
            return env
        for steps in (1,400):
            env = room()
            with patch.object(demo,'Maze2D',return_value=env), contextlib.redirect_stdout(io.StringIO()):
                status, _, data = demo.run(size=32, seed=123, max_steps=steps, render=False,
                    manual_goal=False, benchmark=False, output=None)
            if steps == 1:
                self.assertEqual(status, 'step_limit')
                self.assertTrue(data.data[-1]['timeout'])
            else:
                self.assertEqual(status, 'goal_reached')
                self.assertTrue(data.data[-1]['terminal'])
                self.assertFalse(data.data[-1]['timeout'])
            planner = AStar(robot_radius=.2,safety_margin=.05)
            for i,row in enumerate(data.data):
                self.assertEqual(row['timestep'], i)
                self.assertEqual(row['stage'], row['state'][3])
                self.assertEqual(row['map_seed'], 123)
                belief = row['state'][-32*32:].reshape(32,32)
                self.assertTrue(planner.motion_is_free(row['state'][:2],row['next_state'][:2],belief))
                self.assertTrue(planner.motion_is_free(row['state'][:2],row['next_state'][:2],env.map))
                self.assertIn('edge_ids', row['topology'])
                if i+1 < len(data.data):
                    self.assertFalse(row['terminal'])
                    self.assertFalse(row['timeout'])


if __name__ == '__main__':
    unittest.main()
