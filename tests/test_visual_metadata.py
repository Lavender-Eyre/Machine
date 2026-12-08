"""Visualization recording must remain an observer of navigation and sensing."""
import contextlib
import io
from pathlib import Path
import pickle
import runpy
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np

import demo
from mapping import OccupancyGrid
from sensor import RaySensor
from visual_history import ExplorationHistory


class ObservationCountTests(unittest.TestCase):
    def test_overlapping_rays_count_once_per_scan_without_changing_confidence(self):
        mapping = OccupancyGrid(8)
        scan = [(2, 3, 0), (2, 3, 0), (4, 4, 1), (-1, 0, 1), (8, 0, 0)]
        mapping.update(scan)
        self.assertEqual(mapping.observation_count.dtype, np.uint32)
        self.assertEqual(mapping.observation_count[3, 2], 1)
        self.assertEqual(mapping.observation_count[4, 4], 1)
        self.assertEqual(int(mapping.observation_count.sum()), 2)
        # The existing confidence algorithm still accumulates ray evidence.
        self.assertAlmostEqual(float(mapping.confidence[3, 2]), .7, places=6)
        mapping.update([(2, 3, 0)])
        self.assertEqual(mapping.observation_count[3, 2], 2)
        self.assertEqual(mapping.observation_count[4, 4], 1)
        mapping.update([])
        self.assertEqual(mapping.observation_count[3, 2], 2)

    def test_observation_counter_saturates_instead_of_wrapping(self):
        mapping = OccupancyGrid(4)
        mapping.observation_count[1, 1] = np.iinfo(np.uint32).max
        mapping.update([(1, 1, 0)])
        self.assertEqual(mapping.observation_count[1, 1], np.iinfo(np.uint32).max)


class DemoRecordingTests(unittest.TestCase):
    @staticmethod
    def room():
        np.random.seed(7)
        env = demo.Maze2D(size=32)
        env.map[:] = 1
        env.map[2:-2, 2:-2] = 0
        env.start = np.array([3., 3.])
        env.goal = np.array([27., 27.])
        return env

    def run_demo(self, **kwargs):
        sensors = []

        class CountingSensor(RaySensor):
            def __init__(self, *args, **options):
                super().__init__(*args, **options)
                self.scan_count = 0
                sensors.append(self)

            def scan(self, robot_pos, detail=False):
                self.scan_count += 1
                return super().scan(robot_pos, detail=detail)

        options = dict(max_steps=12, render=False, manual_goal=False,
                       output=None, benchmark=False)
        options.update(kwargs)
        with patch.object(demo, 'Maze2D', return_value=self.room()), \
                patch.object(demo, 'RaySensor', CountingSensor), \
                contextlib.redirect_stdout(io.StringIO()):
            result = demo.run(**options)
        return result, sensors

    def test_headless_default_does_not_allocate_replay(self):
        with patch('visual_history.ExplorationHistory', side_effect=AssertionError('recording disabled')):
            (_, _, dataset), sensors = self.run_demo()
        self.assertIsNone(dataset.metrics['replay_file'])
        self.assertEqual(sensors[0].scan_count, len(dataset.data) + 1)

    def test_recording_captures_real_scans_and_preserves_navigation_and_dataset(self):
        (_, _, baseline), _ = self.run_demo()
        with tempfile.TemporaryDirectory() as directory:
            replay_path = Path(directory) / 'observations.replay.npz'
            dataset_path = Path(directory) / 'transitions.pkl'
            (_, _, recorded), sensors = self.run_demo(
                replay_output=replay_path, output=dataset_path)
            history = ExplorationHistory.load(replay_path)
            self.assertEqual(len(history.frames), len(recorded.data) + 1)
            self.assertEqual(sensors[0].scan_count, len(history.frames))
            self.assertEqual(len(baseline.data), len(recorded.data))
            for before, after in zip(baseline.data, recorded.data):
                for key in ('state', 'action', 'reward', 'next_state', 'stage'):
                    np.testing.assert_array_equal(before[key], after[key])
            with dataset_path.open('rb') as handle:
                saved = pickle.load(handle)
            self.assertIsInstance(saved, list)
            self.assertEqual(len(saved), len(recorded.data))
            self.assertEqual(set(saved[0]), set(recorded.data[0]))
            first, last = history.frames[0], history.frames[-1]
            self.assertEqual(first.step, 0)
            self.assertEqual(first.elapsed, 0.)
            self.assertEqual(first.path_length, 0.)
            self.assertEqual(first.observation_count.max(), 1)
            self.assertEqual(last.step, len(recorded.data))
            self.assertAlmostEqual(last.path_length, recorded.metrics['total_path_length'])
            for frame, transition in zip(history.frames[1:], recorded.data):
                np.testing.assert_array_equal(frame.robot, transition['next_state'][:2])
                np.testing.assert_array_equal(frame.grid, transition['next_state'][11:].reshape(32, 32))
                for x, y, value in frame.scan:
                    self.assertEqual(frame.grid[int(y), int(x)], value)
                if frame.target is None:
                    self.assertEqual(frame.planned_path.shape, (0, 2))
                else:
                    np.testing.assert_array_equal(frame.planned_path[0], frame.robot)

    def test_three_dimensional_default_saves_before_final_window_wait(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'dataset.pkl'
            replay = output.with_suffix('.replay.npz')
            fake = Mock()
            fake.render.return_value = True
            fake.is_running.return_value = True
            fake.wait_until_closed.side_effect = lambda: self.assertTrue(replay.is_file())
            module = types.SimpleNamespace(Maze3DViewer=Mock(return_value=fake))
            with patch.dict(sys.modules, {'viewer_3d': module}):
                (_, _, dataset), _ = self.run_demo(render=True, view='3d', output=output,
                                                  wall_material='metal', inspector=False)
            self.assertEqual(dataset.metrics['replay_file'], str(replay))
            self.assertEqual(module.Maze3DViewer.call_args.kwargs['wall_material'], 'metal')
            fake.attach_history.assert_called_once()
            self.assertFalse(fake.attach_history.call_args.kwargs['inspector'])
            latest = fake.attach_history.call_args.args[0].frames[-1]
            self.assertIs(fake.set_frame.call_args.args[0], latest)
            fake.wait_until_closed.assert_called_once()
            fake.close.assert_called_once()

    def test_cancelled_goal_selection_preserves_existing_files(self):
        with tempfile.TemporaryDirectory() as directory:
            replay = Path(directory) / 'saved.replay.npz'
            output = Path(directory) / 'saved.pkl'
            replay.write_bytes(b'previous replay')
            output.write_bytes(b'previous dataset')
            with patch.object(demo, 'select_goal', return_value=False):
                (status, _, _), sensors = self.run_demo(
                    manual_goal=True, replay_output=replay, output=output)
            self.assertEqual(status, 'cancelled')
            self.assertFalse(sensors)
            self.assertEqual(replay.read_bytes(), b'previous replay')
            self.assertEqual(output.read_bytes(), b'previous dataset')

    def test_post_run_comparison_persists_only_scalar_analysis(self):
        benchmark = Mock()
        benchmark.calculate.return_value = dict(
            status='approximate_reference', reference_path_length=42.,
            continuous_lower_bound=20., comparable=False, actual_coverage=.5,
            reference_coverage=1., reference_route=[[1., 1.], [7., 7.]],
            actual_to_optimal_ratio_bounds=[1., 2.])
        with tempfile.TemporaryDirectory() as directory:
            replay = Path(directory) / 'analysis.replay.npz'
            with patch('coverage_benchmark.CoverageBenchmark', return_value=benchmark), \
                    patch('coverage_benchmark.print_benchmark'):
                (_, _, dataset), sensors = self.run_demo(benchmark=True, replay_output=replay)
            history = ExplorationHistory.load(replay)
            self.assertEqual(history.analysis['status'], 'step_limit')
            comparison = history.analysis['coverage_benchmark']
            self.assertEqual(comparison['reference_path_length'], 42.)
            self.assertFalse(comparison['comparable'])
            self.assertNotIn('reference_route', comparison)
            self.assertNotIn('actual_to_optimal_ratio_bounds', comparison)
            self.assertEqual(sensors[0].scan_count, len(dataset.data)+1)
            self.assertEqual(history.frames[-1].step, len(dataset.data))

    def test_replay_command_does_not_create_environment_or_navigate(self):
        replay = Mock()
        with patch.dict(sys.modules, {'viewer_3d': types.SimpleNamespace(replay_session=replay)}), \
                patch('maze_env.Maze2D', side_effect=AssertionError('replay must not simulate')), \
                patch.object(sys, 'argv', ['demo.py', '--replay', 'saved.replay.npz',
                                          '--speed', '16', '--material', 'metal', '--no-inspector']):
            runpy.run_path(str(Path(demo.__file__)), run_name='__main__')
        replay.assert_called_once_with('saved.replay.npz', speed=16., fps=60.,
                                       wall_height=2.5, wall_material='metal', inspector=False)


if __name__ == '__main__':
    unittest.main(verbosity=2)
