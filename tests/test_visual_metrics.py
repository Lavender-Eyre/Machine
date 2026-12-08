"""Check history-only analysis, time-range isolation and honest comparisons."""

import unittest

import numpy as np

from visual_history import ExplorationHistory
from visual_metrics import ReplayAnalysis


class ReplayAnalysisTests(unittest.TestCase):
    def setUp(self):
        self.history = ExplorationHistory(8, [1, 1], [6, 6])
        self.history.analysis = {}
        self.grid = np.full((8, 8), -1, dtype=np.int8)
        self.grid[1, 1] = 0

    def append(self, robot=(1, 1), stage=0, scan=(), path_length=None, step=None):
        i = len(self.history)
        return self.history.append(
            step=i if step is None else step, robot=robot, grid=self.grid,
            confidence=np.where(self.grid == -1, 0., .8),
            observation_count=np.where(self.grid == -1, 0, i + 1),
            scan=scan, planned_path=[], frontiers=[], target=None, mode='explore',
            stage=stage, elapsed=float(i),
            path_length=float(i if path_length is None else path_length))

    def benchmark(self, **changes):
        benchmark = dict(status='approximate_reference', reference_path_length=10.,
                         continuous_lower_bound=6., reference_coverage=1.,
                         actual_coverage=1., comparable=True, actual_path_length=12.,
                         optimal_path_length=None)
        benchmark.update(changes)
        self.history.analysis['coverage_benchmark'] = benchmark
        return benchmark

    def test_freshness_tracks_travel_segments_not_sensor_rays(self):
        self.append(scan=[[7, 7, 0]], step=0)
        self.append((5, 1), step=4)
        self.append((5, 4), step=10)
        analysis = ReplayAnalysis(self.history)
        ages = analysis.freshness(2)
        np.testing.assert_array_equal(ages[1, 1:5], [6., 6., 6., 6.])
        np.testing.assert_array_equal(ages[1:5, 5], [0., 0., 0., 0.])
        self.assertEqual(ages[7, 7], -1.)
        self.assertEqual(ages[3, 3], -1.)

    def test_freshness_backseek_and_live_append_do_not_leak_future(self):
        self.append()
        self.append((5, 1))
        analysis = ReplayAnalysis(self.history)
        analysis.freshness(1)
        earlier = analysis.freshness(0)
        self.assertEqual(earlier[1, 5], -1.)
        earlier[1, 1] = 1000.
        self.assertEqual(analysis.freshness(0)[1, 1], 0.)
        self.append((5, 5))
        self.assertEqual(analysis.freshness(2)[4, 5], 0.)
        self.assertEqual(analysis.freshness(1)[4, 5], -1.)

    def test_freshness_checkpoints_restore_correct_past_visits(self):
        for i in range(130):
            self.append((1 + i % 6, 1))
        analysis = ReplayAnalysis(self.history)
        np.testing.assert_array_equal(analysis.freshness(129)[1, 1:7], [2, 1, 0, 0, 3, 3])
        np.testing.assert_array_equal(analysis.freshness(65)[1, 1:7], [4, 3, 2, 1, 0, 0])
        self.assertEqual(analysis.freshness(0)[1, 2], -1.)

    def test_diagonal_segment_does_not_count_corner_only_contacts(self):
        self.append((1, 1))
        self.append((5, 5))
        ages = ReplayAnalysis(self.history).freshness(1)
        np.testing.assert_array_equal(np.diag(ages)[1:6], np.zeros(5))
        self.assertEqual(ages[1, 2], -1.)
        self.assertEqual(ages[2, 1], -1.)

    def test_stage_changes_are_real_transitions_up_to_selected_frame(self):
        for stage in (0, 1, 1, 3):
            self.append(stage=stage)
        analysis = ReplayAnalysis(self.history)
        self.assertEqual(analysis.stage_changes(3), [
            dict(index=1, step=1, from_stage=0, to_stage=1),
            dict(index=3, step=3, from_stage=1, to_stage=3)])
        earlier = analysis.stage_changes(1)
        self.assertEqual(len(earlier), 1)
        earlier[0]['to_stage'] = 99
        self.assertEqual(analysis.stage_changes(1)[0]['to_stage'], 1)

    def test_range_summary_reads_only_selected_scans_and_unique_new_cells(self):
        self.append(scan=[[2, 2, 1]], stage=0, path_length=0)
        self.append(scan=[[3, 3, 0]], stage=1, path_length=3)
        self.grid[2, 2] = 0
        self.append((3, 3), scan=[[2, 2, 0]], stage=2, path_length=5)
        self.grid[2, 2] = -1  # Becoming stale does not erase discovery in the range.
        self.append((4, 3), scan=[[3, 3, 0]], stage=2, path_length=7)
        self.append(scan=[[2, 2, 1]], stage=3, path_length=9)
        summary = ReplayAnalysis(self.history).range_summary(3, 1, cell=(2, 2))
        self.assertEqual(summary['steps'], (1, 3))
        self.assertEqual(summary['frame_count'], 3)
        self.assertEqual(summary['path_length_delta'], 4.)
        self.assertEqual(summary['newly_known_cells'], 1)
        self.assertEqual(summary['observation_count'], 3)
        self.assertEqual(summary['stage_changes'], [dict(index=2, step=2, from_stage=1, to_stage=2)])
        self.assertEqual(summary['selected_cell_observations'], [
            dict(index=2, step=2, robot=[3., 3.], value=0)])

    def test_single_frame_range_has_no_invented_motion_or_discoveries(self):
        self.append(scan=[[2, 2, 0]])
        summary = ReplayAnalysis(self.history).range_summary(0, 0, cell=(3, 3))
        self.assertEqual(summary['path_length_delta'], 0.)
        self.assertEqual(summary['newly_known_cells'], 0)
        self.assertEqual(summary['selected_cell_observations'], [])
        self.assertEqual(summary['stage_changes'], [])

    def test_missing_benchmark_does_not_substitute_start_goal_shortest_path(self):
        self.append(path_length=0)
        self.append(path_length=12)
        result = ReplayAnalysis(self.history).path_comparison(1)
        self.assertTrue(np.all(np.isnan(result['ratios'])))
        self.assertIsNone(result['reference_length'])
        self.assertIsNone(result['final_ratio'])
        self.assertFalse(result['comparable'])

    def test_postrun_curve_is_prefix_only_and_final_ratio_needs_final_frame(self):
        self.append(path_length=0)
        self.append(path_length=4)
        self.append((6, 6), path_length=12)
        self.benchmark()
        analysis = ReplayAnalysis(self.history)
        partial = analysis.path_comparison(1)
        np.testing.assert_allclose(partial['ratios'], [0., .4])
        np.testing.assert_array_equal(partial['steps'], [0, 1])
        self.assertIsNone(partial['final_ratio'])
        self.assertFalse(partial['comparable'])
        self.assertIn('partial-frame', partial['note'])
        result = analysis.path_comparison(2)
        self.assertAlmostEqual(result['final_ratio'], 1.2)
        self.assertTrue(result['comparable'])
        self.assertFalse(result['optimal_proven'])
        self.assertIn('approximate', result['label'])
        self.assertEqual(result['lower_bound'], 6.)

    def test_incomplete_or_stale_task_never_gets_efficiency_final_ratio(self):
        self.append(path_length=12)
        for changes in (dict(comparable=False), dict(actual_coverage=.99),
                        dict(actual_path_length=13)):
            with self.subTest(changes=changes):
                self.benchmark(**changes)
                result = ReplayAnalysis(self.history).path_comparison(0)
                self.assertIsNone(result['final_ratio'])
                self.assertFalse(result['comparable'])
                self.assertAlmostEqual(result['ratios'][0], 1.2)

    def test_only_global_proof_can_be_labelled_optimum(self):
        self.append(path_length=12)
        self.benchmark(grid_model_optimum=10., grid_search_status='optimal_grid_model')
        analysis = ReplayAnalysis(self.history)
        self.assertFalse(analysis.path_comparison(0)['optimal_proven'])
        self.benchmark(status='optimal_proven', optimal_path_length=10.)
        result = analysis.path_comparison(0)
        self.assertTrue(result['optimal_proven'])
        self.assertIn('proven full-coverage optimum', result['label'])

    def test_zero_or_unverified_reference_is_not_divided(self):
        self.append(path_length=12)
        for changes in (dict(reference_path_length=0), dict(reference_path_length=float('nan')),
                        dict(reference_coverage=.99)):
            with self.subTest(changes=changes):
                self.benchmark(**changes)
                result = ReplayAnalysis(self.history).path_comparison(0)
                self.assertTrue(np.isnan(result['ratios'][0]))
                self.assertIsNone(result['final_ratio'])

    def test_empty_history_and_invalid_indices_are_explicit(self):
        analysis = ReplayAnalysis(self.history)
        self.assertTrue(np.all(analysis.freshness() == -1))
        self.assertEqual(analysis.stage_changes(), [])
        self.assertEqual(analysis.path_comparison()['ratios'].size, 0)
        with self.assertRaises(IndexError):
            analysis.range_summary(None, None)
        self.append()
        for invalid in (-1, 1, .5, True):
            with self.subTest(index=invalid), self.assertRaises(IndexError):
                analysis.freshness(invalid)
        with self.assertRaises(ValueError):
            analysis.range_summary(0, 0, cell=(8, 0))


if __name__ == '__main__':
    unittest.main()
