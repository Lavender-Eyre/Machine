"""Operation timings include failures and never change operation semantics."""
import contextlib
import io
import unittest
from unittest.mock import patch

from runtime_metrics import RuntimeMetrics


class RuntimeMetricsTests(unittest.TestCase):
    def test_call_forwards_arguments_returns_result_and_reports_units(self):
        metrics = RuntimeMetrics()
        with patch('runtime_metrics.perf_counter', side_effect=[2., 2.012]):
            result = metrics.call('sensing', lambda value, factor=1: value*factor, 7, factor=3)
        self.assertEqual(result, 21)
        metrics.record('sensing', .020)
        row = metrics.summary()['sensing']
        self.assertEqual(row['calls'], 2)
        self.assertAlmostEqual(row['total_seconds'], .032)
        self.assertAlmostEqual(row['mean_ms'], 16.)
        self.assertAlmostEqual(row['p95_ms'], 19.6)
        self.assertAlmostEqual(row['max_ms'], 20.)

    def test_failed_operation_is_timed_and_original_exception_is_preserved(self):
        metrics = RuntimeMetrics()
        failure = RuntimeError('simulated operation failure')

        def fail():
            raise failure

        with patch('runtime_metrics.perf_counter', side_effect=[10., 10.004]):
            with self.assertRaises(RuntimeError) as caught:
                metrics.call('astar', fail)
        self.assertIs(caught.exception, failure)
        row = metrics.summary()['astar']
        self.assertEqual(row['calls'], 1)
        self.assertAlmostEqual(row['total_seconds'], .004)

    def test_empty_and_zero_timings_produce_finite_independent_summaries(self):
        metrics = RuntimeMetrics()
        self.assertEqual(metrics.summary(), {})
        metrics.record('display', -1.)
        metrics.record('sensing', .1)
        first = metrics.summary()
        self.assertEqual(first['display']['total_seconds'], 0.)
        self.assertEqual(first['display']['p95_ms'], 0.)
        first['sensing']['calls'] = 999
        self.assertEqual(metrics.summary()['sensing']['calls'], 1)
        with contextlib.redirect_stdout(io.StringIO()) as output:
            metrics.print_summary()
        self.assertLess(output.getvalue().index('sensing'), output.getvalue().index('display        '))
        self.assertIn('measured wall time', output.getvalue())


if __name__ == '__main__':
    unittest.main(verbosity=2)
