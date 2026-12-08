"""Completion is an online map audit, not a stale string or a nearby goal."""
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import demo
from frontier import FrontierDetector
from stage import StageDetector


class InitiallyEmptyAudit(FrontierDetector):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.calls = 0

    def select_viewpoint(self, *a, **kw):
        self.calls += 1
        if self.calls <= 2:
            self.best_path = []
            self.deferred_count = 0
            self.max_gain = 0
            self.selection_exhaustive = kw.get('exhaustive', False)
            return None
        return super().select_viewpoint(*a, **kw)


class CompletionCertificateTests(unittest.TestCase):
    @staticmethod
    def room():
        np.random.seed(7)
        env = demo.Maze2D(size=32, dynamic=False, dynamic_walls=False, num_dynamic=0)
        env.map[:] = 1
        env.map[2:-2,2:-2] = 0
        env.start, env.goal = np.array([10.,10.]), np.array([12.,10.])
        return env

    def test_detail_scan_does_not_keep_tentative_completion_certificate(self):
        evidence = []
        class RecordedStage(StageDetector):
            def update(self, *a, **kw):
                evidence.append(kw.copy())
                return super().update(*a, **kw)
        with patch.object(demo, 'Maze2D', return_value=self.room()), \
                patch.object(demo, 'FrontierDetector', InitiallyEmptyAudit), \
                patch.object(demo, 'StageDetector', RecordedStage), \
                contextlib.redirect_stdout(io.StringIO()):
            _, _, data = demo.run(size=32, seed=7, render=False, manual_goal=False,
                                  output=None, benchmark=False, max_steps=2)
        self.assertGreater(data.data[0]['new_cells'], 0)
        self.assertFalse(evidence[1]['exploration_finished'])
        self.assertIsNone(evidence[1]['best_information_gain'])

    def test_new_useful_region_reopens_exploration_on_goal_trip(self):
        env = self.room()
        with patch.object(demo, 'Maze2D', return_value=env), \
                patch.object(demo, 'FrontierDetector', InitiallyEmptyAudit), \
                contextlib.redirect_stdout(io.StringIO()):
            status, _, data = demo.run(size=32, seed=7, render=False, manual_goal=False,
                output=None, benchmark=False, detail_scan=False, max_steps=500)
        self.assertEqual(status, 'goal_reached')
        self.assertGreaterEqual(data.metrics['exploration_reopens'], 1)
        self.assertTrue(any(row['mode'] == 'navigate' and row['next_mode'] == 'explore'
                            for row in data.data))
        final = data.data[-1]['next_state'][-32*32:].reshape(32,32)
        self.assertEqual(final[27,27], 0)
        self.assertIsNone(data.data[-1]['failure_reason'])

    def test_budget_reason_is_not_exploration_completion_reason(self):
        with contextlib.redirect_stdout(io.StringIO()):
            status, _, data = demo.run(size=20, seed=7, max_steps=40, render=False,
                manual_goal=False, output=None, benchmark=False, exploration_policy='balanced')
        self.assertEqual(status, 'step_limit')
        self.assertIsNotNone(data.metrics['completion_reason'])
        self.assertEqual(data.data[-1]['failure_reason'], 'exploration_or_navigation_budget_exhausted')
        self.assertTrue(data.data[-1]['timeout'])
        self.assertFalse(data.data[-1]['terminal'])

    def test_comparison_policies_keep_useful_low_gain_gateway_routes(self):
        # The legacy cost cutoff can reject and immediately reselect the same
        # low-gain gateway every step. Region-aware policies already distinguish
        # tiny residues from entrances to large unknown components.
        with patch.object(FrontierDetector, 'route_worthwhile',
                          side_effect=AssertionError('legacy target cutoff used')), \
                contextlib.redirect_stdout(io.StringIO()):
            status, _, data = demo.run(size=32, seed=17, max_steps=800, render=False,
                manual_goal=False, output=None, benchmark=False, exploration_policy='balanced')
        self.assertEqual(status, 'goal_reached')
        self.assertEqual(data.metrics['motion_rejections'], 0)


if __name__ == '__main__':
    unittest.main()
