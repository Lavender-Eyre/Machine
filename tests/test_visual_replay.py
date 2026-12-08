"""Replay can pause an interpolated pose without changing live navigation."""
from contextlib import nullcontext
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import viewer_3d
from viewer_3d import Maze3DViewer
from visual_history import ExplorationHistory


class Clock:
    def __init__(self):
        self.seconds = 10.

    def now(self):
        return self.seconds

    def sleep(self, seconds):
        self.seconds += seconds


class Window:
    def __init__(self):
        self.running = True
        self.images = None
        self.cleared = 0
        self.viewport = SimpleNamespace(width=1280, height=960, left=0, bottom=0)
        self.cam = SimpleNamespace(type=0, lookat=np.array([4., 5., 0.]),
                                   azimuth=17., elevation=-53., distance=12.)

    def lock(self):
        return nullcontext()

    def is_running(self):
        return self.running

    def set_images(self, images):
        self.images = images

    def clear_images(self):
        self.images = None
        self.cleared += 1

    def close(self):
        self.running = False


class ScriptDashboard:
    """Actions occur at outer UI polls; animation polls do not consume them."""
    def __init__(self, actions=()):
        self.live, self.playing, self.closed = False, False, False
        self.index, self.live_index = 0, 0
        self.playback_speed, self.robot_view_enabled = 1., False
        self.actions = list(actions)
        self.polls = 0

    def poll(self, advance=True):
        if not advance:
            return
        self.polls += 1
        if self.polls > 20:
            raise AssertionError('Inspector did not yield after scripted input')
        if not self.actions:
            self.live = True
            return
        action = self.actions.pop(0)
        if callable(action):
            action(self)
        else:
            for key, value in action.items():
                setattr(self, key, value)

    def close(self):
        self.closed = True


class ReplayIsolationTests(unittest.TestCase):
    @staticmethod
    def history():
        history = ExplorationHistory(8, [1, 1], [6, 6])
        grid = np.full((8, 8), -1, dtype=np.int8)
        grid[1:3, 1:4] = 0
        for step in range(3):
            grid[5, 5 + step] = 0
            history.append(
                step=step, robot=[1 + step, 1], grid=grid,
                confidence=np.where(grid == -1, 0., .8),
                observation_count=(grid != -1).astype(np.uint32),
                scan=[[5 + step, 5, 0]], planned_path=[[1 + step, 1], [3, 1]],
                frontiers=[[3, 2]], target=[3, 1], mode='explore', stage=1,
                elapsed=float(step), path_length=float(step))
        return history

    def display(self, active=1, interpolated=True):
        display = Maze3DViewer.__new__(Maze3DViewer)
        display.size, display.motion_speed, display.fps = 8, 8., 60.
        display.cell_size = .5
        display.history, display.dashboard = self.history(), None
        display.viewer, display.closed = Window(), False
        display._reviewing, display._replay_only = False, False
        display._replay_camera_sync, display._follow_during_motion = False, False
        display._heatmap, display._show_hud = False, True
        display._show_robot_view = False
        display._last_ui_poll, display._hud_cache = 0., None
        display._camera_reset, display.heading = False, 0.
        display.mj = SimpleNamespace(MjrRect=lambda *args: args,
                                     mjtCamera=SimpleNamespace(mjCAMERA_FREE=0))
        presented = []

        def draw():
            if not display.is_running():
                return False
            display._consume_robot_view_toggle()
            if display._replay_camera_sync or display._follow_during_motion:
                display._sync_replay_camera(display.viewer.cam)
            presented.append(dict(
                index=display._active_index, robot=display.robot.copy(),
                grid=display._known.copy(), path=np.asarray(display.path).copy(),
                reviewing=display._reviewing, heatmap=display._heatmap,
                heading=display.heading, speed=display.motion_speed,
                camera_lookat=display.viewer.cam.lookat.copy(),
                camera_azimuth=display.viewer.cam.azimuth))
            return True

        display._draw_current = draw
        display._apply_recorded_frame(active)
        if interpolated:
            display.robot = display.robot + [0.5, 0.]
            display.path.append(display.robot.copy())
            display.heading = .25
            display.set_frame(display.history.frames[2])
        presented.clear()
        return display, presented

    def run_inspector(self, display):
        clock = Clock()
        with patch.object(viewer_3d.time, 'perf_counter', side_effect=clock.now), \
                patch.object(viewer_3d.time, 'sleep', side_effect=clock.sleep):
            display._pump_inspector()
        return clock

    def test_mid_motion_review_restores_exact_pose_pending_scan_and_path(self):
        display, presented = self.display()
        original_path = np.array(display.path)
        old_grid = display._known.copy()
        # Enter playback at a later recorded frame while live motion is half
        # way between recorded poses. Entry must snap, not plan from that pose.
        display.dashboard = ScriptDashboard([
            {'index': 2, 'playing': True}, {},
            {'index': 0, 'playing': False}, {'live': True},
        ])
        self.run_inspector(display)
        np.testing.assert_array_equal(display.robot, [2.5, 1.])
        np.testing.assert_array_equal(display.path, original_path)
        np.testing.assert_array_equal(display._known, old_grid)
        self.assertEqual(display.heading, .25)
        self.assertIs(display._frame, display.history.frames[1])
        self.assertIs(display._pending_frame, display.history.frames[2])
        self.assertEqual(display._active_index, 1)
        self.assertEqual(display._pending_index, 2)
        self.assertFalse(display._reviewing)
        # A scrub into the past has only that frame's observations and trace.
        historical = [entry for entry in presented if entry['index'] == 0]
        self.assertTrue(historical)
        for entry in historical:
            self.assertEqual(entry['grid'][5, 6], -1)
            self.assertEqual(entry['grid'][5, 7], -1)
            np.testing.assert_array_equal(entry['path'], [[1., 1.]])

    def test_last_playback_frame_is_interpolated_when_playing_turns_off(self):
        display, presented = self.display(active=2, interpolated=False)
        display.dashboard = ScriptDashboard([
            {'index': 0, 'playing': True}, {},
            {'index': 1}, {'index': 2, 'playing': False}, {'live': True},
        ])
        with patch.object(display, 'render', wraps=display.render) as render:
            self.run_inspector(display)
        self.assertEqual(render.call_count, 2)
        np.testing.assert_array_equal(render.call_args_list[0].args[0], [2., 1.])
        np.testing.assert_array_equal(render.call_args_list[1].args[0], [3., 1.])
        # The last segment includes intermediate poses and never reveals the
        # last scan before its endpoint is displayed.
        last_segment = [entry for entry in presented
                        if entry['reviewing'] and 2 < entry['robot'][0] < 3]
        self.assertTrue(last_segment)
        self.assertTrue(all(entry['grid'][5, 7] == -1 for entry in last_segment))

    def test_closing_inspector_resumes_live_instead_of_stalling(self):
        display, _ = self.display()
        display.dashboard = ScriptDashboard([{'index': 0}, {}, {'closed': True}])
        self.run_inspector(display)
        self.assertTrue(display.is_running())
        self.assertFalse(display._reviewing)
        self.assertLessEqual(display.dashboard.polls, 3)
        np.testing.assert_array_equal(display.robot, [2.5, 1.])
        self.assertIs(display._pending_frame, display.history.frames[2])

    def test_closing_3d_window_exits_review_and_does_not_reopen(self):
        display, presented = self.display()

        def close_window(_dashboard):
            display.viewer.close()

        display.dashboard = ScriptDashboard([{'index': 0}, {}, close_window])
        self.run_inspector(display)
        count = len(presented)
        self.assertFalse(display.is_running())
        self.assertFalse(display._reviewing)
        self.assertFalse(display.render([3, 1], display.history.frames[2].grid,
                                        path=[[1, 1], [2, 1], [3, 1]]))
        self.assertEqual(len(presented), count)
        display.close()
        self.assertTrue(display.dashboard.closed)

    def test_offline_live_button_shows_last_frame(self):
        display, _ = self.display(active=0, interpolated=False)
        display._replay_only = True
        display.dashboard = ScriptDashboard([{'live': True}])
        self.run_inspector(display)
        self.assertEqual(display._active_index, 2)
        np.testing.assert_array_equal(display.robot, [3, 1])
        np.testing.assert_array_equal(display._known, display.history.frames[2].grid)
        self.assertIsNone(display._pending_frame)

    def test_offline_review_exit_keeps_final_scene_instead_of_restoring_start(self):
        display, _ = self.display(active=0, interpolated=False)
        display._replay_only = True
        display.dashboard = ScriptDashboard([{'index': 1}, {}, {'live': True}])
        self.run_inspector(display)
        self.assertEqual(display._active_index, 2)
        np.testing.assert_array_equal(display.robot, [3, 1])

    def test_heatmap_key_refreshes_paused_replay_without_changing_frame(self):
        display, presented = self.display()

        def toggle_heatmap(_dashboard):
            display._on_key(ord('H'))

        display.dashboard = ScriptDashboard([
            {'index': 0}, {}, toggle_heatmap, {'live': True},
        ])
        self.run_inspector(display)
        paused = [entry for entry in presented if entry['reviewing'] and entry['index'] == 0]
        self.assertTrue(any(not entry['heatmap'] for entry in paused))
        self.assertTrue(any(entry['heatmap'] for entry in paused))
        self.assertTrue(all(entry['grid'][5, 7] == -1 for entry in paused))

    def test_hiding_hud_removes_previously_presented_image(self):
        display, _ = self.display(interpolated=False)
        display._update_hud()
        self.assertIsNotNone(display.viewer.images)
        display._on_key(ord('M'))
        display._update_hud()
        self.assertIsNone(display.viewer.images)
        self.assertEqual(display.viewer.cleared, 1)
        display._on_key(ord('M'))
        display._update_hud()
        self.assertIsNotNone(display.viewer.images)

    def test_resizing_to_small_viewport_never_crashes_hud(self):
        display, _ = self.display(interpolated=False)
        display._update_hud()
        for width, height in [(600, 400), (200, 150), (0, 0), (1280, 960)]:
            with self.subTest(width=width, height=height):
                display.viewer.viewport.width = width
                display.viewer.viewport.height = height
                display._update_hud()
        self.assertIsNotNone(display.viewer.images)

    def test_replay_speed_multipliers_shorten_time_without_skipping_path_corners(self):
        durations = {}
        for multiplier in (1., 2., 4.):
            with self.subTest(multiplier=multiplier):
                display, presented = self.display(active=0, interpolated=False)
                history = ExplorationHistory(8, [1, 1], [6, 6])
                points = ([1., 1.], [3., 1.], [3., 4.])
                for step, (position, heading) in enumerate(zip(points, [0., 0., np.pi/2])):
                    source = display.history.frames[step]
                    history.append(step=step, robot=position, grid=source.grid,
                                   confidence=source.confidence,
                                   observation_count=source.observation_count,
                                   scan=source.scan, planned_path=[], frontiers=[],
                                   target=None, mode='explore', stage=1,
                                   elapsed=step, path_length=(0., 2., 5.)[step],
                                   heading=heading)
                display.history = history
                display._reviewing = True
                display.dashboard = ScriptDashboard()
                display.dashboard.playback_speed = multiplier
                display._apply_recorded_frame(0)
                presented.clear()
                before = history.trajectory().copy()
                clock = Clock()
                started = clock.seconds
                with patch.object(viewer_3d.time, 'perf_counter', side_effect=clock.now), \
                        patch.object(viewer_3d.time, 'sleep', side_effect=clock.sleep):
                    display._apply_recorded_frame(1, animate=True)
                    display._apply_recorded_frame(2, animate=True)
                durations[multiplier] = clock.seconds-started
                trace = np.vstack([points[0], *[entry['robot'] for entry in presented]])
                self.assertTrue(np.all(np.isclose(trace[:, 1], 1.) |
                                       np.isclose(trace[:, 0], 3.)))
                self.assertTrue(np.any(np.all(np.isclose(trace, [3., 1.]), axis=1)))
                self.assertAlmostEqual(float(np.linalg.norm(np.diff(trace, axis=0), axis=1).sum()), 5.)
                self.assertTrue({1, 2}.issubset({entry['index'] for entry in presented}))
                self.assertTrue(np.all(np.linalg.norm(np.diff(trace, axis=0), axis=1)
                                       <= 8.*multiplier/60 + 1e-8))
                self.assertEqual(display.motion_speed, 8.)
                self.assertFalse(display._follow_during_motion)
                np.testing.assert_array_equal(display.robot, points[-1])
                np.testing.assert_array_equal(history.trajectory(), before)
                self.assertAlmostEqual(display.heading, np.pi/2)
        self.assertAlmostEqual(durations[2.], durations[1.]/2, places=8)
        self.assertAlmostEqual(durations[4.], durations[1.]/4, places=8)

    def test_seek_and_stationary_playback_restore_explicit_recorded_heading(self):
        display, presented = self.display(active=0, interpolated=False)
        history = ExplorationHistory(8, [1, 1], [6, 6])
        for step, (position, heading) in enumerate(zip(
                ([1., 1.], [2., 1.], [2., 1.]), (.35, np.pi/3, -.75))):
            source = display.history.frames[step]
            history.append(step=step, robot=position, heading=heading,
                           grid=source.grid, confidence=source.confidence,
                           observation_count=source.observation_count,
                           scan=source.scan, planned_path=[], frontiers=[],
                           target=None, mode='explore', stage=1,
                           elapsed=step, path_length=min(step, 1))
        display.history = history
        display._reviewing = True
        display.dashboard = ScriptDashboard()
        camera = display.viewer.cam
        original_lookat, original_azimuth = camera.lookat.copy(), camera.azimuth
        for index in (1, 0, 2, 1):
            display._apply_recorded_frame(index)
            self.assertEqual(display.heading, history.frames[index].heading)
            np.testing.assert_array_equal(camera.lookat, original_lookat)
            self.assertEqual(camera.azimuth, original_azimuth)
        old_position = display.robot.copy()
        clock = Clock()
        with patch.object(viewer_3d.time, 'perf_counter', side_effect=clock.now), \
                patch.object(viewer_3d.time, 'sleep', side_effect=clock.sleep):
            display._apply_recorded_frame(2, animate=True)
        np.testing.assert_array_equal(display.robot, old_position)
        self.assertEqual(display.heading, -.75)
        self.assertEqual(clock.seconds, 10.)
        self.assertEqual(display.motion_speed, 8.)

    def test_replay_keeps_manual_main_camera_and_live_restores_motion_state(self):
        display, presented = self.display()
        camera = display.viewer.cam
        camera.type, camera.azimuth = 7, 123.
        camera.elevation, camera.distance = -43., 22.
        camera.lookat[:] = [4., -2., 9.]
        original_path = np.array(display.path)
        original_history = display.history.trajectory().copy()
        display.dashboard = ScriptDashboard([
            {'index': 0}, {}, {'index': 1, 'playing': True}, {'live': True},
        ])
        display.dashboard.playback_speed = 4.
        self.run_inspector(display)
        replayed = [entry for entry in presented if entry['reviewing']]
        self.assertTrue(replayed)
        for entry in replayed:
            np.testing.assert_array_equal(entry['camera_lookat'], [4., -2., 9.])
            self.assertEqual(entry['camera_azimuth'], 123.)
        self.assertEqual(camera.type, 7)
        self.assertEqual(camera.azimuth, 123.)
        self.assertEqual(camera.elevation, -43.)
        self.assertEqual(camera.distance, 22.)
        np.testing.assert_array_equal(camera.lookat, [4., -2., 9.])
        np.testing.assert_array_equal(display.robot, [2.5, 1.])
        np.testing.assert_array_equal(display.path, original_path)
        np.testing.assert_array_equal(display.history.trajectory(), original_history)
        self.assertEqual(display.heading, .25)
        self.assertEqual(display.motion_speed, 8.)
        self.assertIs(display._pending_frame, display.history.frames[2])

    def test_robot_view_toggle_and_seek_do_not_move_manual_main_camera(self):
        display, _ = self.display(active=0, interpolated=False)
        display._reviewing = True
        display.dashboard = ScriptDashboard()
        display.dashboard.robot_view_enabled = False
        camera = display.viewer.cam
        old_lookat, old_azimuth = camera.lookat.copy(), camera.azimuth
        display._apply_recorded_frame(2)
        np.testing.assert_array_equal(camera.lookat, old_lookat)
        self.assertEqual(camera.azimuth, old_azimuth)
        display.dashboard.robot_view_enabled = True
        display._sync_replay_camera(camera)
        np.testing.assert_array_equal(camera.lookat, old_lookat)
        self.assertEqual(camera.azimuth, old_azimuth)
        display._apply_recorded_frame(0)
        np.testing.assert_array_equal(camera.lookat, old_lookat)
        self.assertEqual(camera.azimuth, old_azimuth)

    def test_v_key_toggles_current_robot_view_visibility_and_syncs_dashboard(self):
        display, _ = self.display(active=0, interpolated=False)
        camera = display.viewer.cam
        old_lookat, old_azimuth = camera.lookat.copy(), camera.azimuth
        self.assertFalse(display._robot_view_visible())
        display._on_key(ord('V'))
        self.assertTrue(display._robot_view_visible())
        display._consume_robot_view_toggle()
        display.dashboard = ScriptDashboard()
        # A panel action may disagree with the last keyboard-only state. V
        # must toggle the visible state, not an outdated internal flag.
        display.dashboard.robot_view_enabled = False
        self.assertFalse(display._robot_view_visible())
        display._on_key(ord('V'))
        self.assertTrue(display._robot_view_visible())
        # Native key callbacks only queue the change; the render thread owns
        # updates to dashboard/Matplotlib controls.
        self.assertFalse(display.dashboard.robot_view_enabled)
        display._consume_robot_view_toggle()
        self.assertTrue(display._show_robot_view)
        self.assertTrue(display.dashboard.robot_view_enabled)
        display._on_key(ord('v'))
        self.assertFalse(display._robot_view_visible())
        display._consume_robot_view_toggle()
        self.assertFalse(display._show_robot_view)
        self.assertFalse(display.dashboard.robot_view_enabled)
        np.testing.assert_array_equal(camera.lookat, old_lookat)
        self.assertEqual(camera.azimuth, old_azimuth)

    def test_map_and_robot_panels_have_independent_visibility_without_gl(self):
        display, _ = self.display(active=0, interpolated=False)
        display._show_robot_view = True
        camera = display.viewer.cam
        old_lookat, old_azimuth = camera.lookat.copy(), camera.azimuth

        def robot_pixels(width, height):
            return np.zeros((height, width, 3), dtype=np.uint8)

        with patch.object(display, '_render_robot_view', side_effect=robot_pixels) as render:
            display._update_hud()
            self.assertTrue(render.called)
            self.assertIsInstance(display.viewer.images, list)
            self.assertEqual(len(display.viewer.images), 2)
            for rect, pixels in display.viewer.images:
                self.assertEqual(pixels.shape, (rect[3], rect[2], 3))
            display._on_key(ord('M'))
            display._update_hud()
            self.assertEqual(len(display.viewer.images), 1)
            display._on_key(ord('V'))
            display._update_hud()
            self.assertIsNone(display.viewer.images)
        np.testing.assert_array_equal(camera.lookat, old_lookat)
        self.assertEqual(camera.azimuth, old_azimuth)

    def test_failed_replay_animation_does_not_leave_live_speed_multiplied(self):
        display, _ = self.display(active=0, interpolated=False)
        display.dashboard = ScriptDashboard()
        display.dashboard.playback_speed = 4.
        initial_position = display.robot.copy()
        with patch.object(display, 'render', side_effect=RuntimeError('window failure')):
            with self.assertRaisesRegex(RuntimeError, 'window failure'):
                display._apply_recorded_frame(1, animate=True)
        self.assertEqual(display.motion_speed, 8.)
        self.assertFalse(display._follow_during_motion)
        np.testing.assert_array_equal(display.robot, initial_position)


if __name__ == '__main__':
    unittest.main()
