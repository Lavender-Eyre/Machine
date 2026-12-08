"""Check viewer lifecycle and navigation parity without opening a 3D window."""
import contextlib
import io
import pickle
import sys
import tempfile
from pathlib import Path
from types import ModuleType
import unittest
from unittest.mock import Mock, patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import demo


class RecordingViewer:
    def __init__(self, size, start, goal, cell_size=0.5, wall_height=2.5,
                 open_window=True, close_after=None, motion_speed=4.0, fps=60,
                 wall_material='stone'):
        self.size = size
        self.start = np.asarray(start).copy()
        self.goal = np.asarray(goal).copy()
        self.wall_height = wall_height
        self.motion_speed, self.fps = motion_speed, fps
        self.running = open_window
        self.close_after = close_after
        self.frames = []
        self.events = ['created']
        self.wait_position = None

    def attach_history(self, history, inspector=True):
        self.history = history

    def set_frame(self, frame):
        self.frame = frame

    def render(self, robot, known, frontiers=None, path=None, target=None):
        if not self.running:
            raise AssertionError('The demo attempted to reopen a closed viewer')
        self.frames.append(dict(robot=np.asarray(robot).copy(), grid=known.copy(),
                                path=np.asarray(path).copy(),
                                target=None if target is None else np.asarray(target).copy()))
        self.events.append('render')
        if self.close_after is not None and len(self.frames) >= self.close_after:
            self.running = False
        return self.running

    def is_running(self):
        return self.running

    def wait_until_closed(self):
        if not self.running:
            raise AssertionError('The demo waited for an already closed viewer')
        self.events.append('wait')
        self.wait_position = self.frames[-1]['robot'].copy()
        # This models the user closing the final scene, rather than a timer.
        self.running = False

    def close(self):
        self.events.append('close')
        self.running = False


class ThreeDDemoTests(unittest.TestCase):
    @staticmethod
    def room():
        np.random.seed(7)
        env = demo.Maze2D(size=32)
        env.map[:] = 1
        env.map[2:-2, 2:-2] = 0
        env.map[5:24, 16] = 1
        env.start = np.array([3., 3.])
        env.goal = np.array([26., 26.])
        return env

    @staticmethod
    def viewer_module(factory):
        module = ModuleType('viewer_3d')
        module.Maze3DViewer = factory
        return module

    def simulate(self, env, **kwargs):
        options = dict(size=32, max_steps=500, render=True, manual_goal=False,
                       output=None, benchmark=False, view='3d', render_every=1)
        options.update(kwargs)
        with patch.object(demo, 'Maze2D', return_value=env), \
                contextlib.redirect_stdout(io.StringIO()) as log:
            result = demo.run(**options)
        return result, log.getvalue()

    def test_cancel_goal_picker_never_constructs_viewer_or_overwrites_output(self):
        factory = Mock(side_effect=AssertionError('Viewer constructed before goal selection'))
        env = self.room()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'existing.pkl'
            original = b'preserve existing data'
            output.write_bytes(original)
            with patch.dict(sys.modules, {'viewer_3d': self.viewer_module(factory)}), \
                    patch.object(demo, 'select_goal', return_value=False), \
                    patch.object(demo, 'Robot', side_effect=AssertionError('Motion started after cancel')):
                (status, _, data), _ = self.simulate(env, manual_goal=True, output=output)
            self.assertEqual(status, 'cancelled')
            self.assertFalse(data.data)
            self.assertEqual(output.read_bytes(), original)
            factory.assert_not_called()

    def test_headless_3d_does_not_import_viewer(self):
        # Importing a module explicitly set to None raises ModuleNotFoundError.
        with patch.dict(sys.modules, {'viewer_3d': None}):
            (status, _, data), _ = self.simulate(self.room(), render=False)
        self.assertEqual(status, 'goal_reached')
        self.assertEqual(data.metrics['view'], 'headless')
        self.assertTrue(data.data)

    def test_closing_during_motion_saves_actions_without_reopening_or_benchmark(self):
        instances = []

        def factory(*args, **kwargs):
            instance = RecordingViewer(*args, close_after=3, **kwargs)
            instances.append(instance)
            return instance

        # Even importing the benchmark is an error in a manually stopped run.
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'interrupted.pkl'
            with patch.dict(sys.modules, {'viewer_3d': self.viewer_module(factory),
                                           'coverage_benchmark': None}):
                (status, _, data), log = self.simulate(
                    self.room(), output=output, benchmark=True)
            saved = pickle.loads(output.read_bytes())
        self.assertEqual(status, 'window_closed')
        self.assertEqual(len(instances), 1)
        viewer = instances[0]
        self.assertEqual(len(viewer.frames), 3)
        self.assertEqual(len(saved), 2)
        self.assertEqual(len(saved), len(data.data))
        self.assertTrue(any(np.linalg.norm(row['action']) > 0 for row in saved))
        self.assertEqual(data.metrics['completion_reason'], 'simulation_window_closed')
        self.assertEqual(data.metrics['coverage_benchmark_skipped'], 'simulation_window_closed')
        self.assertNotIn('wait', viewer.events)
        self.assertEqual(viewer.events.count('close'), 1)
        self.assertIn('Offline coverage comparison skipped', log)

    def test_completed_goal_stays_visible_until_manual_close(self):
        env = self.room()
        viewer = RecordingViewer(env.size, env.start, env.goal)
        events = []

        def pick_goal(_env):
            events.append('goal_selected')
            return True

        def factory(*args, **kwargs):
            self.assertEqual(events, ['goal_selected'])
            events.append('viewer_created')
            self.assertEqual(kwargs['wall_height'], 3.0)
            self.assertEqual(kwargs['motion_speed'], 2.0)
            self.assertEqual(kwargs['fps'], 30)
            return viewer

        with patch.dict(sys.modules, {'viewer_3d': self.viewer_module(factory)}), \
                patch.object(demo, 'select_goal', side_effect=pick_goal):
            (status, _, data), _ = self.simulate(env, manual_goal=True, wall_height=3.0,
                                               motion_speed=2.0, render_fps=30)
        self.assertEqual(status, 'goal_reached')
        self.assertEqual(viewer.events[-3:], ['render', 'wait', 'close'])
        self.assertEqual(viewer.events.count('close'), 1)
        np.testing.assert_array_equal(viewer.wait_position, env.goal)
        np.testing.assert_array_equal(viewer.frames[-1]['robot'], data.data[-1]['next_state'][:2])
        self.assertTrue(np.any(viewer.frames[0]['grid'] == -1))
        np.testing.assert_array_equal(viewer.frames[0]['robot'], env.start)
        # Every accepted movement is retained, even when rendering is throttled.
        movements = sum(np.linalg.norm(row['action']) > 1e-6 for row in data.data)
        self.assertEqual(len(viewer.frames[-1]['path']), movements + 1)

    def test_2d_and_3d_have_identical_navigation_and_length(self):
        env2d, env3d = self.room(), self.room()
        np.testing.assert_array_equal(env2d.map, env3d.map)
        with patch.object(env2d, 'render') as render2d, patch.object(plt, 'show') as show:
            (status2d, coverage2d, data2d), _ = self.simulate(env2d, view='2d', render_every=8)
        self.assertTrue(render2d.called)
        show.assert_called_once_with(block=True)
        viewer = RecordingViewer(env3d.size, env3d.start, env3d.goal)
        with patch.dict(sys.modules, {'viewer_3d': self.viewer_module(Mock(return_value=viewer))}):
            (status3d, coverage3d, data3d), _ = self.simulate(env3d, render_every=8)
        self.assertEqual(status2d, 'goal_reached')
        self.assertEqual(status3d, status2d)
        self.assertEqual(coverage3d, coverage2d)
        self.assertEqual(data3d.metrics['total_path_length'], data2d.metrics['total_path_length'])
        self.assertEqual(len(data3d.data), len(data2d.data))
        # A large 2D render interval must not make the 3D robot jump eight moves.
        self.assertEqual(len(viewer.frames), len(data3d.data)+2)
        for frame, row in zip(viewer.frames[1:-1], data3d.data):
            np.testing.assert_array_equal(frame['robot'], row['next_state'][:2])
        for first, second in zip(data2d.data, data3d.data):
            for field in ('state', 'action', 'next_state'):
                np.testing.assert_array_equal(first[field], second[field])
            self.assertEqual(first['reward'], second['reward'])
            self.assertEqual(first['stage'], second['stage'])
        np.testing.assert_array_equal(env2d.path_history, env3d.path_history)


if __name__ == '__main__':
    unittest.main(verbosity=2)
