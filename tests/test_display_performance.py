"""Scene reuse and adaptive playback preserve belief/trajectory semantics."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

import viewer_3d
from viewer_3d import Maze3DViewer
from visual_history import ExplorationHistory


class Clock:
    def __init__(self, seconds=10.):
        self.seconds = seconds
        self.slept = 0.

    def now(self):
        return self.seconds

    def sleep(self, seconds):
        self.slept += seconds
        self.seconds += seconds


def history():
    result = ExplorationHistory(8, [1, 1], [6, 6])
    grid = np.full((8, 8), -1, dtype=np.int8)
    grid[:4, :4] = 0
    grid[1, 4] = 1
    for step in range(3):
        if step:
            grid[1, 5] = 1
            grid[2, 4] = 0
        result.append(step=step, robot=[1 + step, 1], grid=grid,
                      confidence=np.where(grid == -1, 0., .8 if step < 2 else .2),
                      observation_count=(grid != -1).astype(np.uint32),
                      scan=[[1 + step, 1, 0]], planned_path=[], frontiers=[],
                      target=None, mode='explore', stage=1,
                      elapsed=step, path_length=step)
    return result


class ScenePrefixTests(unittest.TestCase):
    def setUp(self):
        try:
            import mujoco
        except ImportError:
            self.skipTest('MuJoCo is required for actual scene geometry checks')
        self.mj = mujoco
        self.display = Maze3DViewer(8, [1, 1], [6, 6], open_window=False)
        self.display._show_robot_view = False
        self.display.history = history()
        self.scene = mujoco.MjvScene(self.display.model, maxgeom=1000)
        self.display._apply_recorded_frame(1)

    def tearDown(self):
        if hasattr(self, 'display'):
            self.display.close()

    def wall_centers(self):
        return [tuple(np.round(geom.pos[:2] / self.display.cell_size, 6))
                for geom in self.scene.geoms[:self.scene.ngeom]
                if geom.type == self.mj.mjtGeom.mjGEOM_BOX
                and np.isclose(geom.size[2], self.display.wall_height / 2)]

    def test_motion_reuses_map_and_history_only_frame_or_belief_rebuilds_prefixes(self):
        display = self.display
        with patch.object(display, '_fill_scene', wraps=display._fill_scene) as fill:
            display._update_main_scene(self.scene)
            self.assertEqual([c.kwargs['part'] for c in fill.call_args_list],
                             ['map', 'history', 'moving'])
            map_count = display._main_map_count
            map_positions = np.array([g.pos.copy() for g in self.scene.geoms[:map_count]])
            map_sizes = np.array([g.size.copy() for g in self.scene.geoms[:map_count]])
            fill.reset_mock()
            for x in (2.1, 2.2, 2.3):
                display.robot = np.array([x, 1.])
                display._motion_trail = [np.array([2., 1.]), display.robot.copy()]
                display._update_main_scene(self.scene)
            self.assertEqual([c.kwargs['part'] for c in fill.call_args_list], ['moving'] * 3)
            np.testing.assert_array_equal([g.pos for g in self.scene.geoms[:map_count]], map_positions)
            np.testing.assert_array_equal([g.size for g in self.scene.geoms[:map_count]], map_sizes)
            # New metadata/confidence does not rebuild an unchanged map while
            # confidence tinting is disabled.
            fill.reset_mock()
            display._frame = display.history.frames[2]
            display._scene_revision += 1
            display._update_main_scene(self.scene)
            self.assertEqual([c.kwargs['part'] for c in fill.call_args_list], ['history', 'moving'])
            fill.reset_mock()
            display._heatmap = True
            display._update_main_scene(self.scene)
            self.assertEqual([c.kwargs['part'] for c in fill.call_args_list], ['map', 'history', 'moving'])
            fill.reset_mock()
            display._frame = display.history.frames[1]
            display._update_main_scene(self.scene)
            self.assertEqual([c.kwargs['part'] for c in fill.call_args_list], ['map', 'history', 'moving'])

    def test_known_map_or_destination_scene_change_invalidates_geometry(self):
        display = self.display
        display._update_main_scene(self.scene)
        self.assertIn((4.5, 1.), self.wall_centers())
        # The adjacent wall cells were merged; seeking back must remove the
        # later observed cell, not just shorten the trajectory.
        display._apply_recorded_frame(0)
        display._update_main_scene(self.scene)
        self.assertEqual(self.wall_centers(), [(4., 1.)])
        other_scene = self.mj.MjvScene(display.model, maxgeom=1000)
        with patch.object(display, '_fill_scene', wraps=display._fill_scene) as fill:
            display._update_main_scene(other_scene)
        self.assertEqual([c.kwargs['part'] for c in fill.call_args_list], ['map', 'history', 'moving'])

    def test_seek_and_live_restore_never_retain_future_walls(self):
        display = self.display
        drawn = []

        def draw():
            display._update_main_scene(self.scene)
            drawn.append((display._reviewing, display._active_index, self.wall_centers()))
            return True

        display._draw_current = draw
        display._update_main_scene(self.scene)
        dashboard = SimpleNamespace(closed=False, live=False, playing=False,
                                    index=0, robot_view_enabled=False)
        polls = 0

        def poll(advance=True):
            nonlocal polls
            if advance:
                polls += 1
                if polls == 3:
                    dashboard.live = True
                if polls > 4:
                    raise AssertionError('Replay inspection failed to return')

        dashboard.poll = poll
        dashboard.close = lambda: setattr(dashboard, 'closed', True)
        display.dashboard = dashboard
        clock = Clock()
        with patch.object(viewer_3d.time, 'perf_counter', side_effect=clock.now), \
                patch.object(viewer_3d.time, 'sleep', side_effect=clock.sleep):
            display._pump_inspector()
        past = [walls for reviewing, index, walls in drawn if reviewing and index == 0]
        self.assertTrue(past)
        self.assertTrue(all(walls == [(4., 1.)] for walls in past))
        self.assertEqual(drawn[-1], (False, 1, [(4.5, 1.)]))
        np.testing.assert_array_equal(display.robot, [2., 1.])


class AnimationBudgetTests(unittest.TestCase):
    def test_slow_draw_consumes_frame_budget_and_keeps_corners_and_single_arrival(self):
        display = Maze3DViewer.__new__(Maze3DViewer)
        display.size, display.robot, display.heading = 8, np.array([1., 1.]), 0.
        display.motion_speed, display.fps = 4., 60.
        display.closed, display._known, display._history_count = False, None, 0
        display.frontiers, display.path, display.target = [], [], None
        display.rectangles, display.history, display._pending_frame = {}, None, None
        display._scene_revision, display._motion_trail = 0, []
        display.viewer = SimpleNamespace(is_running=lambda: True)
        clock, samples = Clock(0.), []
        cost = .08

        def draw():
            clock.seconds += cost
            samples.append((display.robot.copy(), display._known.copy()))
            return True

        display._draw_current, display._pump_inspector = draw, lambda: None
        known = np.full((8, 8), -1, dtype=np.int8)
        known[1, 1] = 0
        updated = known.copy()
        updated[3, 3] = 0
        with patch.object(viewer_3d.time, 'perf_counter', side_effect=clock.now), \
                patch.object(viewer_3d.time, 'sleep', side_effect=clock.sleep):
            display.render([1., 1.], known, path=[[1., 1.]])
            samples.clear()
            clock.seconds, clock.slept = 0., 0.
            display._frame_draw_cost = cost
            display.render([3., 3.], updated, path=[[1., 1.], [3., 1.], [3., 3.]])
        trace = np.vstack([[1., 1.], *[sample[0] for sample in samples]])
        self.assertTrue(np.all(np.isclose(trace[:, 1], 1.) | np.isclose(trace[:, 0], 3.)))
        self.assertTrue(np.any(np.all(np.isclose(trace, [3., 1.]), axis=1)))
        self.assertAlmostEqual(float(np.linalg.norm(np.diff(trace, axis=0), axis=1).sum()), 4.)
        self.assertLess(len(samples), 20)  # GPU load reduces redundant interpolation only.
        self.assertAlmostEqual(clock.seconds, len(samples) * cost)
        self.assertLess(clock.slept, 1e-7)
        at_goal = [grid for position, grid in samples if np.allclose(position, [3., 3.])]
        self.assertEqual(len(at_goal), 1)
        np.testing.assert_array_equal(at_goal[0], updated)
        self.assertTrue(all(grid[3, 3] == -1 for _, grid in samples[:-1]))


class OverlayBudgetTests(unittest.TestCase):
    def test_motion_uploads_are_throttled_but_seek_and_toggles_are_immediate(self):
        display = Maze3DViewer.__new__(Maze3DViewer)
        display.history, display.dashboard = history(), None
        display._reviewing, display._replay_only = False, False
        display._show_hud, display._show_robot_view = True, False
        display._hud_cache, display._hud_layout_key = None, None
        display._last_hud_time, display._force_hud = -np.inf, False
        display._scene_revision, display.heading = 0, 0.
        display.viewer = SimpleNamespace(
            viewport=SimpleNamespace(width=1280, height=960, left=0, bottom=0),
            set_images=Mock(), clear_images=Mock())
        display.mj = SimpleNamespace(MjrRect=lambda *args: args)

        def panels(width, height):
            if display._show_hud or display._robot_view_visible():
                return [(0, 0, 10, 10, np.zeros((10, 10, 3), dtype=np.uint8))]
            return []

        display._overlay_panels = Mock(side_effect=panels)
        display._draw_current = lambda: (display._update_hud() or True)
        clock = Clock(0.)
        with patch.object(viewer_3d.time, 'perf_counter', side_effect=clock.now):
            display._apply_recorded_frame(0)
            self.assertEqual(display.viewer.set_images.call_count, 1)
            for time_at in (.01, .02, .049):
                clock.seconds = time_at
                display.robot = np.array([1. + time_at, 1.])
                display._update_hud()
            self.assertEqual(display.viewer.set_images.call_count, 1)
            clock.seconds = .05
            display.robot = np.array([1.1, 1.])
            display._update_hud()
            self.assertEqual(display.viewer.set_images.call_count, 2)
            clock.seconds = .051
            display._apply_recorded_frame(1)
            self.assertEqual(display.viewer.set_images.call_count, 3)
            clock.seconds = .052
            display._on_key(ord('M'))
            display._update_hud()
            self.assertEqual(display.viewer.clear_images.call_count, 1)
            clock.seconds = .053
            display._on_key(ord('V'))
            display._update_hud()
            self.assertEqual(display.viewer.set_images.call_count, 4)


if __name__ == '__main__':
    unittest.main()
