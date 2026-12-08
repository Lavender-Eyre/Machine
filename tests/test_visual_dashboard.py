"""Headless checks for truthful history display and nonblocking UI controls."""
import types
import unittest
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from visual_dashboard import ExplorationDashboard, render_hud


class FakeHistory:
    def __init__(self):
        self.size = 10
        self.start = np.array([1., 1.])
        self.goal = np.array([8., 8.])
        self.analysis = {}
        self.frames = []
        for index in range(3):
            grid = np.full((10, 10), -1, dtype=np.int8)
            grid[1:4, 1:4+index] = 0
            grid[0, 1:4+index] = 1
            count = np.where(grid != -1, index+1, 0).astype(np.uint32)
            confidence = np.where(grid != -1, .25*(index+1), 0.)
            scan = np.array([[1, 1, 0], [index+3, 2, 0]])
            self.frames.append(types.SimpleNamespace(
                step=index*10, robot=np.array([index+1., 2.]), grid=grid,
                observation_count=count, confidence=confidence, scan=scan,
                planned_path=np.array([[index+1., 2.], [index+3., 2.]]),
                frontiers=np.array([[index+3., 2.]]), target=np.array([index+3., 2.]),
                mode='explore', stage=index, coverage=float(np.mean(grid != -1)),
                elapsed=index*.3, path_length=float(index)))

    def trajectory(self, index):
        return np.array([frame.robot for frame in self.frames[:index+1]])


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.history = FakeHistory()
        self.dashboard = ExplorationDashboard(self.history, interactive=False)

    def tearDown(self):
        self.dashboard.close()
        plt.close('all')

    def test_hud_shape_color_and_no_mutation(self):
        before = self.history.frames[0].grid.copy()
        image = render_hud(self.history, 0)
        self.assertEqual(image.shape, (410, 300, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertGreater(len(np.unique(image.reshape(-1, 3), axis=0)), 12)
        np.testing.assert_array_equal(before, self.history.frames[0].grid)
        self.assertEqual(render_hud(self.history, 1, width=200, height=280).shape,
                         (280, 200, 3))

    def test_hud_does_not_read_future(self):
        before = render_hud(self.history, 0)
        future = self.history.frames[2]
        future.grid[:] = 0
        future.confidence[:] = 1.
        future.observation_count[:] = 9999
        future.coverage = 1.
        future.robot[:] = 8.
        future.planned_path[:] = 8.
        np.testing.assert_array_equal(before, render_hud(self.history, 0))

    def test_compact_hud_presets_and_minimum_dimensions(self):
        image = render_hud(self.history, 0, compact=True)
        self.assertEqual(image.shape, (220, 180, 3))
        self.assertEqual(image.dtype, np.uint8)
        self.assertGreater(len(np.unique(image[24:180, 12:168].reshape(-1, 3), axis=0)), 8)
        small = render_hud(self.history, 0, width=120, height=156, compact=True)
        self.assertEqual(small.shape, (156, 120, 3))
        with self.assertRaises(ValueError):
            render_hud(self.history, 0, width=120, height=155, compact=True)
        with self.assertRaises(ValueError):
            render_hud(self.history, 0, width=120, height=156)
        self.assertEqual(render_hud(self.history, 0).shape, (410, 300, 3))

    def test_compact_text_fits_and_never_reads_future(self):
        self.history.frames[0].step = 12345678
        self.history.frames[0].path_length = 12345678.5
        before = render_hud(self.history, 0, width=120, height=156, compact=True)
        # Text is fitted inside an eight-pixel margin, not clipped by the edge.
        background = np.array([16, 27, 40], dtype=np.uint8)
        self.assertTrue(np.any(before[121:152, 8:112] != background))
        self.assertTrue(np.all(before[121:, :8] == background))
        self.assertTrue(np.all(before[121:, 112:] == background))
        self.assertTrue(np.all(before[-4:] == background))
        future = self.history.frames[-1]
        future.grid[:] = 0
        future.observation_count[:] = 9999
        future.robot[:] = 8.
        future.coverage = 1.
        np.testing.assert_array_equal(before, render_hud(
            self.history, 0, width=120, height=156, compact=True))

    def test_slider_pauses_and_displays_prefix_only(self):
        self.dashboard.slider.set_val(0)
        self.assertFalse(self.dashboard.live)
        self.assertFalse(self.dashboard.playing)
        self.assertEqual(self.dashboard.index, 0)
        np.testing.assert_array_equal(self.dashboard.chart_line.get_xdata(), [0])
        self.assertEqual(len(self.dashboard.trajectory_artist.get_segments()), 0)
        np.testing.assert_array_equal(self.dashboard.plan_artist.get_xdata(), [1., 3.])
        self.assertIn('REPLAY', self.dashboard.map_axes.get_title())

    def test_live_tracks_new_frames_and_slider_range(self):
        self.dashboard.slider.set_val(0)
        self.history.frames.append(self.history.frames[-1])
        self.dashboard.update()
        self.assertEqual(self.dashboard.index, 0)
        self.assertEqual(self.dashboard.slider.valmax, 3)
        self.dashboard._on_live()
        self.assertTrue(self.dashboard.live)
        self.assertEqual(self.dashboard.index, 3)
        self.assertEqual(self.dashboard.slider.val, 3)

    def test_update_preserves_control_flags(self):
        self.dashboard.live = False
        self.dashboard.playing = True
        self.dashboard.update(1)
        self.assertFalse(self.dashboard.live)
        self.assertTrue(self.dashboard.playing)

    def test_live_index_holds_at_presented_3d_frame(self):
        self.dashboard.live_index = 0
        self.dashboard.update()
        self.assertTrue(self.dashboard.live)
        self.assertEqual(self.dashboard.index, 0)
        np.testing.assert_array_equal(self.dashboard.chart_line.get_xdata(), [0])
        self.dashboard.poll(advance=False)
        self.assertEqual(self.dashboard.index, 0)
        self.dashboard.live_index = 1
        self.dashboard.update()
        self.assertEqual(self.dashboard.index, 1)
        self.dashboard.slider.set_val(0)
        self.dashboard.update()
        self.assertEqual(self.dashboard.index, 0)
        self.dashboard._on_live()
        self.assertEqual(self.dashboard.index, 1)
        self.dashboard.live_index = None
        self.dashboard.update()
        self.assertEqual(self.dashboard.index, 2)

    def test_map_ticks_legend_and_slider_have_separate_space(self):
        self.dashboard.figure.canvas.draw()
        renderer = self.dashboard.figure.canvas.get_renderer()
        legend = self.dashboard.legend_text.get_window_extent(renderer)
        slider = self.dashboard.slider.ax.get_window_extent(renderer)
        tick_boxes = [label.get_window_extent(renderer)
                      for label in self.dashboard.map_axes.get_xticklabels()
                      if label.get_visible()]
        self.assertGreater(min(box.y0 for box in tick_boxes), legend.y1+8)
        self.assertGreater(legend.y0, slider.y1+8)

    def test_playback_advances_without_skipping_and_stops(self):
        self.dashboard._on_play()
        self.assertEqual(self.dashboard.index, 0)
        self.assertTrue(self.dashboard.playing)
        with patch('visual_dashboard.time.monotonic',
                   return_value=self.dashboard._last_tick+5.):
            self.dashboard.poll(advance=False)
        self.assertEqual(self.dashboard.index, 0)
        with patch('visual_dashboard.time.monotonic',
                   return_value=self.dashboard._last_tick+.2):
            self.dashboard.poll()
        self.assertEqual(self.dashboard.index, 1)
        with patch('visual_dashboard.time.monotonic',
                   return_value=self.dashboard._last_tick+.2):
            self.dashboard.poll()
        self.assertEqual(self.dashboard.index, 2)
        self.assertFalse(self.dashboard.playing)
        self.assertFalse(self.dashboard.live)

    def test_click_known_cell_reads_past_scan(self):
        self.dashboard.update(1)
        self.dashboard._on_click(types.SimpleNamespace(
            inaxes=self.dashboard.map_axes, xdata=3.1, ydata=2., button=1))
        info = self.dashboard.last_inspection
        self.assertEqual(info['cell'], (3, 2))
        self.assertTrue(info['known'])
        self.assertEqual(info['count'], 2)
        self.assertEqual(info['last_observation']['step'], 0)
        np.testing.assert_array_equal(info['last_observation']['robot'], [1., 2.])
        self.assertIn('Latest scan: step 0', self.dashboard.inspection_text.get_text())

    def test_replay_unknown_does_not_show_later_observation(self):
        self.dashboard.slider.set_val(0)
        self.dashboard._on_click(types.SimpleNamespace(
            inaxes=self.dashboard.map_axes, xdata=4., ydata=2., button=1))
        self.assertFalse(self.dashboard.last_inspection['known'])
        self.assertIsNone(self.dashboard.last_inspection['last_observation'])
        self.assertIn('Not observed', self.dashboard.inspection_text.get_text())
        self.dashboard.update(1)
        self.assertTrue(self.dashboard.last_inspection['known'])
        self.assertEqual(self.dashboard.last_inspection['last_observation']['step'], 10)

    def test_heatmap_toggle_and_no_redraw_for_identical_index(self):
        original = self.dashboard.map_image.get_array().copy()
        self.dashboard._on_heat()
        self.assertEqual(self.dashboard.view, 'confidence')
        self.assertIn('not localization uncertainty', self.dashboard.legend_text.get_text())
        self.assertFalse(np.array_equal(original, self.dashboard.map_image.get_array()))
        with patch.object(self.dashboard.figure.canvas, 'draw_idle') as redraw:
            self.dashboard.update()
            redraw.assert_not_called()

    def test_single_frame_slider_and_close(self):
        self.dashboard.close()
        self.history.frames = self.history.frames[:1]
        self.dashboard = ExplorationDashboard(self.history, interactive=False)
        self.assertEqual(self.dashboard.slider.valmax, 1)
        self.dashboard.slider.set_val(1)
        self.assertEqual(self.dashboard.index, 0)
        self.dashboard._on_play()
        with patch('visual_dashboard.time.monotonic',
                   return_value=self.dashboard._last_tick+.2):
            self.dashboard.poll()
        self.assertFalse(self.dashboard.playing)
        self.assertEqual(render_hud(self.history, 0).shape, (410, 300, 3))
        self.dashboard.close()
        self.assertTrue(self.dashboard.closed)
        self.dashboard.poll()

    def test_post_run_ratio_refreshes_same_frame_and_labels_partial_coverage(self):
        self.assertEqual(len(self.dashboard.ratio_line.get_xdata()), 0)
        self.assertIn('No post-run', self.dashboard.comparison_text.get_text())
        self.history.analysis = {'coverage_benchmark': {
            'status': 'reference_only', 'reference_path_length': 2.,
            'reference_coverage': 1., 'actual_path_length': 2.,
            'actual_coverage': 1., 'comparable': True, 'continuous_lower_bound': 1.}}
        self.dashboard.update()
        np.testing.assert_allclose(self.dashboard.ratio_line.get_ydata(), [0., .5, 1.])
        self.assertEqual(self.dashboard.path_comparison['final_ratio'], 1.)
        self.assertIn('approximate', self.dashboard.comparison_text.get_text())
        self.assertIn('Reference: 2.0 cells | Lower bound: 1.0',
                      self.dashboard.reference_text.get_text())
        self.assertIn('Final comparable ratio: 1.000', self.dashboard.reference_text.get_text())
        self.dashboard.update(1)
        np.testing.assert_array_equal(self.dashboard.ratio_line.get_xdata(), [0, 10])
        self.assertIsNone(self.dashboard.path_comparison['final_ratio'])
        self.history.analysis['coverage_benchmark']['actual_coverage'] = .9
        self.dashboard.update(2)
        self.assertIsNone(self.dashboard.path_comparison['final_ratio'])
        self.assertIn('not a comparable', self.dashboard.comparison_text.get_text())
        self.assertIn('Final comparable ratio: N/A', self.dashboard.reference_text.get_text())

    def test_stage_lines_are_limited_to_selected_prefix(self):
        self.assertEqual(len(self.dashboard.stage_artists), 4)
        self.assertEqual(self.dashboard.stage_artists[1].get_text(), 'S0->S1')
        self.dashboard.update(0)
        self.assertFalse(self.dashboard.stage_artists)
        self.dashboard.update(1)
        self.assertEqual(len(self.dashboard.stage_artists), 2)
        np.testing.assert_array_equal(self.dashboard.stage_artists[0].get_xdata(), [10, 10])

    def test_visit_freshness_distinguishes_scanned_cells_from_robot_visits(self):
        self.dashboard._on_heat()
        self.dashboard._on_heat()
        self.assertEqual(self.dashboard.view, 'freshness')
        image = self.dashboard.map_image.get_array()
        np.testing.assert_array_equal(image[9, 9], [16, 27, 40])
        np.testing.assert_array_equal(image[1, 1], [78, 89, 99])
        self.assertFalse(np.array_equal(image[2, 1], image[2, 3]))
        self.assertIn('never visited', self.dashboard.legend_text.get_text())
        self.dashboard.update(0)
        image = self.dashboard.map_image.get_array()
        np.testing.assert_array_equal(image[2, 3], [78, 89, 99])
        self.dashboard._on_heat()
        self.assertEqual(self.dashboard.view, 'count')

    def test_stage_labels_at_both_edges_stay_inside_without_moving_events(self):
        self.dashboard.close()
        self.history = FakeHistory()
        self.history.frames[-1].step = 200
        self.dashboard = ExplorationDashboard(self.history, interactive=False)
        first_line, first_label, last_line, last_label = self.dashboard.stage_artists
        np.testing.assert_array_equal(first_line.get_xdata(), [10, 10])
        np.testing.assert_array_equal(last_line.get_xdata(), [200, 200])
        self.assertEqual(first_label.get_ha(), 'left')
        self.assertEqual(last_label.get_ha(), 'right')
        self.dashboard.figure.canvas.draw()
        renderer = self.dashboard.figure.canvas.get_renderer()
        chart = self.dashboard.chart_axes.get_window_extent(renderer)
        for label in (first_label, last_label):
            bounds = label.get_window_extent(renderer)
            self.assertGreater(bounds.x0, chart.x0+2)
            self.assertLess(bounds.x1, chart.x1-2)

    def test_speed_follow_and_single_frame_controls_do_not_change_history(self):
        robots = [frame.robot.copy() for frame in self.history.frames]
        self.dashboard._on_previous()
        self.assertEqual(self.dashboard.index, 1)
        self.assertFalse(self.dashboard.live)
        self.assertFalse(self.dashboard.playing)
        self.dashboard._on_next()
        self.assertEqual(self.dashboard.index, 2)
        self.dashboard._on_play()
        with patch('visual_dashboard.time.monotonic', return_value=self.dashboard._last_tick+.07):
            self.dashboard.poll()
        self.assertEqual(self.dashboard.index, 0)
        self.dashboard._on_speed()
        self.assertEqual(self.dashboard.playback_speed, 2.)
        with patch('visual_dashboard.time.monotonic', return_value=self.dashboard._last_tick+.07):
            self.dashboard.poll()
        self.assertEqual(self.dashboard.index, 1)
        self.dashboard._on_speed()
        self.assertEqual(self.dashboard.playback_speed, 4.)
        self.dashboard._on_speed()
        self.assertEqual(self.dashboard.playback_speed, 1.)
        self.dashboard.playback_step_rate = 16.
        with patch('visual_dashboard.time.monotonic', return_value=self.dashboard._last_tick+.07):
            self.dashboard.poll()
        self.assertEqual(self.dashboard.index, 2)
        self.dashboard._on_follow()
        self.assertFalse(self.dashboard.follow_robot)
        self.dashboard._on_follow()
        self.assertTrue(self.dashboard.follow_robot)
        for before, frame in zip(robots, self.history.frames):
            np.testing.assert_array_equal(before, frame.robot)

    def test_robot_view_toggle_and_legacy_alias_share_only_inset_visibility(self):
        self.assertTrue(self.dashboard.robot_view_enabled)
        self.assertIs(self.dashboard.robot_view_button, self.dashboard.follow_button)
        self.assertEqual(self.dashboard.robot_view_button.label.get_text(), 'Robot view: on')
        previous = (self.dashboard.index, self.dashboard.live, self.dashboard.playing)
        self.dashboard._on_robot_view()
        self.assertFalse(self.dashboard.robot_view_enabled)
        self.assertFalse(self.dashboard.follow_robot)
        self.assertEqual(self.dashboard.robot_view_button.label.get_text(), 'Robot view: off')
        self.dashboard.follow_robot = True
        self.assertTrue(self.dashboard.robot_view_enabled)
        self.assertEqual(self.dashboard.robot_view_button.label.get_text(), 'Robot view: on')
        # A main-window key binding can set the new attribute directly, and the
        # legacy attribute plus independent-panel button immediately agree.
        self.dashboard.robot_view_enabled = False
        self.assertFalse(self.dashboard.follow_robot)
        self.assertEqual(self.dashboard.robot_view_button.label.get_text(), 'Robot view: off')
        self.dashboard._toggle_follow()
        self.assertTrue(self.dashboard.robot_view_enabled)
        self.assertEqual(previous, (self.dashboard.index, self.dashboard.live, self.dashboard.playing))

    def test_interval_detail_reuses_window_and_preserves_single_cell_inspector(self):
        self.dashboard._on_click(types.SimpleNamespace(
            inaxes=self.dashboard.map_axes, xdata=1., ydata=1., button=1))
        old_inspection = self.dashboard.inspection_text.get_text()
        self.dashboard._on_range_select(0, 20)
        window = self.dashboard.range_figure
        summary = self.dashboard.last_range_summary
        self.assertEqual(summary['steps'], (0, 20))
        self.assertEqual(summary['path_length_delta'], 2.)
        self.assertEqual(len(summary['selected_cell_observations']), 3)
        self.assertEqual(len(summary['stage_changes']), 2)
        self.assertEqual(self.dashboard.inspection_text.get_text(), old_inspection)
        self.dashboard._on_range_select(8, 22)
        self.assertIs(self.dashboard.range_figure, window)
        self.assertEqual(self.dashboard.last_range_summary['steps'], (10, 20))
        self.assertEqual(len(plt.get_fignums()), 2)
        self.dashboard._on_click(types.SimpleNamespace(
            inaxes=self.dashboard.map_axes, xdata=4., ydata=2., button=1))
        records = self.dashboard.last_range_summary['selected_cell_observations']
        self.assertEqual([record['step'] for record in records], [10])
        self.dashboard.update(0)
        self.assertEqual(self.dashboard.last_range_summary['steps'], (0, 0))
        self.assertEqual(self.dashboard.last_range_summary['selected_cell_observations'], [])
        self.assertIn('No observation', self.dashboard.range_observation_text.get_text())

    def test_interval_clamps_future_selection_and_ignores_outside_cell(self):
        self.dashboard.update(0)
        self.dashboard._on_range_select(10, 9999)
        self.assertEqual(self.dashboard.last_range_summary['steps'], (0, 0))
        self.dashboard._on_click(types.SimpleNamespace(
            inaxes=self.dashboard.map_axes, xdata=-1., ydata=2., button=1))
        self.assertIsNone(self.dashboard.selected_cell)
        self.dashboard.close()
        self.assertIsNone(self.dashboard.range_figure)

    def test_analysis_labels_controls_and_plot_do_not_overlap(self):
        self.history.analysis = {'coverage_benchmark': {
            'status': 'reference_only', 'reference_path_length': 2.,
            'reference_coverage': 1., 'actual_path_length': 2.,
            'actual_coverage': 1., 'comparable': True}}
        self.dashboard.update()
        self.dashboard.figure.canvas.draw()
        renderer = self.dashboard.figure.canvas.get_renderer()
        note = self.dashboard.comparison_text.get_window_extent(renderer)
        chart = self.dashboard.chart_axes.get_window_extent(renderer)
        self.assertGreater(note.y0, chart.y1+5)
        self.assertLess(note.x1, self.dashboard.figure.bbox.x1-10)
        summary = self.dashboard.summary_text.get_window_extent(renderer)
        reference = self.dashboard.reference_text.get_window_extent(renderer)
        inspection = self.dashboard.inspection_text.get_window_extent(renderer)
        self.assertGreater(summary.y0, reference.y1+5)
        self.assertGreater(reference.y0, inspection.y1+5)
        for button in (self.dashboard.live_button, self.dashboard.play_button,
                       self.dashboard.prev_button, self.dashboard.next_button,
                       self.dashboard.speed_button, self.dashboard.follow_button,
                       self.dashboard.heat_button):
            text = button.label.get_window_extent(renderer)
            box = button.ax.get_window_extent(renderer)
            self.assertGreaterEqual(text.x0, box.x0+2)
            self.assertLessEqual(text.x1, box.x1-2)

    def test_programmatic_slider_sync_requests_only_one_full_redraw(self):
        with patch.object(self.dashboard.figure.canvas, 'draw_idle') as draw:
            self.dashboard.update(0)
        draw.assert_called_once()
        self.assertEqual(self.dashboard.slider.val, 0)
        self.assertTrue(self.dashboard.slider.drawon)

    def test_live_refresh_throttles_plot_but_processes_events_and_updates_index(self):
        self.dashboard.update(0)
        self.dashboard.live_index = 1
        with patch.object(self.dashboard.figure.canvas, 'draw_idle') as draw, \
                patch.object(self.dashboard.figure.canvas, 'flush_events') as events, \
                patch('visual_dashboard.time.monotonic', return_value=self.dashboard._last_draw+.05):
            self.dashboard.poll(advance=False)
        events.assert_called_once()
        draw.assert_not_called()
        self.assertEqual(self.dashboard.index, 1)
        np.testing.assert_array_equal(self.dashboard.chart_line.get_xdata(), [0])
        with patch.object(self.dashboard.figure.canvas, 'draw_idle') as draw, \
                patch('visual_dashboard.time.monotonic', return_value=self.dashboard._last_draw+.21):
            self.dashboard.poll(advance=False)
        draw.assert_called_once()
        np.testing.assert_array_equal(self.dashboard.chart_line.get_xdata(), [0, 10])

    def test_seek_controls_and_terminal_frame_bypass_refresh_limit(self):
        self.dashboard.update(0)
        with patch.object(self.dashboard.figure.canvas, 'draw_idle') as draw, \
                patch('visual_dashboard.time.monotonic', return_value=self.dashboard._last_draw+.001):
            self.dashboard.update(1)
        draw.assert_called_once()
        np.testing.assert_array_equal(self.dashboard.chart_line.get_xdata(), [0, 10])
        self.history.frames[-1].target = None
        self.history.frames[-1].mode = 'navigate'
        self.dashboard.live_index = 2
        with patch.object(self.dashboard.figure.canvas, 'draw_idle') as draw, \
                patch('visual_dashboard.time.monotonic', return_value=self.dashboard._last_draw+.001):
            self.dashboard.update()
        draw.assert_called_once()
        self.assertEqual(self.dashboard.slider.val, 2)

    def test_fixed_interval_does_not_rescan_records_on_each_new_live_frame(self):
        self.dashboard.select_range(0, 1)
        summary = self.dashboard.last_range_summary
        with patch.object(self.dashboard.analysis, 'range_summary', wraps=self.dashboard.analysis.range_summary) as scan, \
                patch.object(self.dashboard.range_figure.canvas, 'draw_idle') as draw:
            self.dashboard.update(2)
            self.dashboard._update_range_details()
        scan.assert_not_called()
        draw.assert_not_called()
        self.assertIs(self.dashboard.last_range_summary, summary)
        self.dashboard.selected_cell = (1, 1)
        with patch.object(self.dashboard.analysis, 'range_summary', wraps=self.dashboard.analysis.range_summary) as scan:
            self.dashboard._update_range_details()
        scan.assert_called_once()

    def test_plot_cache_keeps_exact_prefix_and_stage_artists_without_recreation(self):
        points, steps, coverages = self.dashboard._plot_prefix(2)
        before = self.dashboard._plot_points
        old_artists = tuple(self.dashboard.stage_artists)
        self.dashboard._update_chart_analysis()
        self.assertEqual(tuple(self.dashboard.stage_artists), old_artists)
        short, short_steps, _ = self.dashboard._plot_prefix(0)
        self.assertIs(before, self.dashboard._plot_points)
        self.assertTrue(np.shares_memory(points, short))
        np.testing.assert_array_equal(short_steps, [0])
        np.testing.assert_array_equal(short, [self.history.frames[0].robot])
        np.testing.assert_array_equal(steps, [0, 10, 20])
        np.testing.assert_allclose(coverages, [frame.coverage*100 for frame in self.history.frames])


if __name__ == '__main__':
    unittest.main()
