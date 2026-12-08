"""Playback keeps accepted geometry, bounded speeds, and window lifecycle."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import viewer_3d
from viewer_3d import Maze3DViewer, motion_frames


class FakeClock:
    def __init__(self):
        self.seconds = 0.0

    def now(self):
        return self.seconds

    def sleep(self, seconds):
        self.seconds += seconds


class MotionFrameTests(unittest.TestCase):
    def test_right_angle_keeps_corner_length_and_speed_limits(self):
        start = np.array([0., 0.])
        frames = list(motion_frames(start, 0., [[2., 0.], [2., 3.]],
                                    speed=4., fps=60, turn_rate=np.pi))
        points = np.vstack([start, *[frame[1] for frame in frames]])
        times = np.array([frame[0] for frame in frames])
        headings = np.array([0., *[frame[2] for frame in frames]])
        self.assertTrue(np.all(times > 0))
        self.assertTrue(np.all(times <= 1/60 + 1e-12))
        self.assertTrue(np.all(np.linalg.norm(np.diff(points, axis=0), axis=1)
                               <= 4.*times + 1e-12))
        self.assertTrue(np.all(np.abs(np.diff(headings)) <= np.pi*times + 1e-12))
        self.assertTrue(np.all(np.isclose(points[:, 1], 0.) | np.isclose(points[:, 0], 2.)))
        self.assertTrue(np.any(np.all(np.isclose(points, [2., 0.]), axis=1)))
        self.assertAlmostEqual(float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum()), 5.)
        np.testing.assert_array_equal(points[-1], [2., 3.])

    def test_speed_setting_controls_duration_on_straight_segments(self):
        fast = list(motion_frames([0., 0.], 0., [[8., 0.]], speed=4.))
        slow = list(motion_frames([0., 0.], 0., [[8., 0.]], speed=2.))
        self.assertAlmostEqual(sum(frame[0] for frame in fast), 2.)
        self.assertAlmostEqual(sum(frame[0] for frame in slow), 4.)
        self.assertEqual(len(slow), 2*len(fast))
        np.testing.assert_array_equal(fast[-1][1], slow[-1][1])

    def test_heading_across_pi_uses_shortest_arc(self):
        initial, desired = np.pi-.05, -np.pi+.05
        target = 4*np.array([np.cos(desired), np.sin(desired)])
        frames = list(motion_frames([0., 0.], initial, [target]))
        headings = np.array([initial, *[frame[2] for frame in frames]])
        self.assertTrue(np.all(np.diff(headings) >= 0))
        self.assertAlmostEqual(headings[-1]-headings[0], .1)
        self.assertAlmostEqual(np.cos(headings[-1]), np.cos(desired))
        self.assertAlmostEqual(np.sin(headings[-1]), np.sin(desired))
        np.testing.assert_array_equal(frames[-1][1], target)

    def test_empty_and_duplicate_segments_have_no_stationary_frames(self):
        self.assertEqual(list(motion_frames([1., 2.], .4, [])), [])
        self.assertEqual(list(motion_frames([1., 2.], .4, [[1., 2.], [1., 2.]])), [])
        unique = list(motion_frames([0., 0.], 0., [[1., 0.]]))
        repeated = list(motion_frames([0., 0.], 0., [[0., 0.], [1., 0.], [1., 0.]]))
        self.assertEqual(len(unique), len(repeated))
        np.testing.assert_allclose([f[1] for f in unique], [f[1] for f in repeated])


class RenderMotionTests(unittest.TestCase):
    @staticmethod
    def display(interactive=True, close_at=None):
        # Exercise render and history tracking without importing MuJoCo or GL.
        display = Maze3DViewer.__new__(Maze3DViewer)
        display.size, display.robot, display.heading = 8, np.array([1., 1.]), 0.
        display.motion_speed, display.fps = 4., 60
        display.closed, display._known, display._history_count = False, None, 0
        display.frontiers, display.path, display.target = [], [], None
        display.rectangles = {}
        window = SimpleNamespace(running=True)
        window.is_running = lambda: window.running
        display.viewer = window if interactive else None
        presented = []

        def present():
            presented.append((display.robot.copy(), display.heading,
                              None if display._known is None else display._known.copy(),
                              np.asarray(display.path).copy()))
            if close_at is not None and len(presented) >= close_at:
                window.running = False
            return display.is_running()

        display._present = present
        return display, presented

    def test_skipped_render_steps_follow_full_polyline_and_reveal_scan_after_arrival(self):
        display, presented = self.display()
        known = np.full((8, 8), -1)
        known[1, 1] = 0
        display.render([1., 1.], known, path=[[1., 1.]])
        updated = known.copy()
        updated[4, 3] = 0
        clock = FakeClock()
        with patch.object(viewer_3d.time, 'perf_counter', side_effect=clock.now), \
                patch.object(viewer_3d.time, 'sleep', side_effect=clock.sleep):
            self.assertTrue(display.render([3., 4.], updated,
                                           path=[[1., 1.], [3., 1.], [3., 4.]]))
        points = np.array([frame[0] for frame in presented])
        self.assertTrue(np.all(np.isclose(points[:, 1], 1.) | np.isclose(points[:, 0], 3.)))
        self.assertTrue(np.any(np.all(np.isclose(points, [3., 1.]), axis=1)))
        self.assertGreater(len(presented), 60)
        self.assertGreaterEqual(clock.seconds, 1.25-1e-9)
        for frame in presented[:-1]:
            np.testing.assert_array_equal(frame[2], known)
            np.testing.assert_array_equal(frame[3][-1], frame[0])
        np.testing.assert_array_equal(presented[-1][2], updated)
        np.testing.assert_array_equal(display.robot, [3., 4.])
        self.assertEqual(display._history_count, 3)
        np.testing.assert_array_equal(display.path, [[1., 1.], [3., 1.], [3., 4.]])

        presented.clear()
        with patch.object(viewer_3d.time, 'perf_counter', side_effect=clock.now), \
                patch.object(viewer_3d.time, 'sleep', side_effect=clock.sleep):
            display.render([3., 5.], updated,
                           path=[[1., 1.], [3., 1.], [3., 4.], [3., 5.]])
        self.assertTrue(all(np.isclose(frame[0][0], 3.) and frame[0][1] >= 4.
                            for frame in presented))
        np.testing.assert_array_equal(display.robot, [3., 5.])

    def test_closed_window_interrupts_playback_without_teleport_or_reopen(self):
        display, presented = self.display(close_at=3)
        known = np.zeros((8, 8), dtype=int)
        display.render([1., 1.], known, path=[[1., 1.]])
        clock = FakeClock()
        with patch.object(viewer_3d.time, 'perf_counter', side_effect=clock.now), \
                patch.object(viewer_3d.time, 'sleep', side_effect=clock.sleep):
            self.assertFalse(display.render([7., 1.], known, path=[[1., 1.], [7., 1.]]))
        self.assertTrue(display.closed)
        self.assertEqual(len(presented), 3)
        self.assertLess(clock.seconds, .1)
        self.assertGreater(display.robot[0], 1.)
        self.assertLess(display.robot[0], 7.)
        self.assertFalse(display.render([7., 1.], known, path=[[1., 1.], [7., 1.]]))
        self.assertEqual(len(presented), 3)

    def test_offscreen_and_stationary_renders_do_not_sleep(self):
        for interactive in (False, True):
            with self.subTest(interactive=interactive):
                display, presented = self.display(interactive=interactive)
                known = np.zeros((8, 8), dtype=int)
                with patch.object(viewer_3d.time, 'sleep', side_effect=AssertionError('Unexpected delay')):
                    display.render([1., 1.], known, path=[[1., 1.]])
                    display.render([1., 1.], known, path=[[1., 1.], [1., 1.]])
                    if not interactive:
                        display.render([3., 4.], known,
                                       path=[[1., 1.], [3., 1.], [3., 4.]])
                expected = [1., 1.] if interactive else [3., 4.]
                np.testing.assert_array_equal(presented[-1][0], expected)


if __name__ == '__main__':
    unittest.main(verbosity=2)
