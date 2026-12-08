"""Wall-clock measurements of real operations; never inputs to navigation."""
from collections import defaultdict
from time import perf_counter
import numpy as np


class RuntimeMetrics:
    def __init__(self):
        self.samples = defaultdict(list)

    def record(self, name, seconds):
        self.samples[name].append(max(0., float(seconds)))

    def call(self, name, operation, *args, **kwargs):
        began = perf_counter()
        try:
            return operation(*args, **kwargs)
        finally:
            self.record(name, perf_counter()-began)

    def summary(self):
        result = {}
        for name, values in self.samples.items():
            values = np.asarray(values, dtype=float)
            result[name] = dict(calls=len(values), total_seconds=float(values.sum()),
                                mean_ms=float(values.mean()*1000),
                                p95_ms=float(np.percentile(values, 95)*1000),
                                max_ms=float(values.max()*1000))
        return result

    def print_summary(self):
        print('Runtime profile (measured wall time; display includes UI interaction):')
        for name, row in sorted(self.summary().items(),
                                key=lambda item: -item[1]['total_seconds']):
            print(f"  {name:14s} total={row['total_seconds']:.3f}s "
                  f"mean={row['mean_ms']:.2f}ms p95={row['p95_ms']:.2f}ms "
                  f"calls={row['calls']}")
        print('  Viewpoint selection includes its internal path searches; no simulated speed estimates.')
