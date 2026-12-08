"""Historical sparse-graph optimization parity; semantic graph tested separately."""
import importlib.util
from pathlib import Path
import time
import unittest
from unittest.mock import patch

import numpy as np

from legacy_topology_graph import CellGraph


BASELINE_PATH = Path(__file__).resolve().parent / 'fixtures' / 'topology_before.py'


def baseline_class():
    if not BASELINE_PATH.is_file():
        raise unittest.SkipTest('Frozen tests/fixtures/topology_before.py is required')
    spec = importlib.util.spec_from_file_location('frozen_incremental_graph_reference', BASELINE_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CellGraph


def assert_graph_equal(test, current, reference, grid):
    nodes, edges = current.build(grid)
    old_nodes, old_edges = reference.build(grid)
    # Exact float values, directed edge orientation and list ordering matter:
    # stage discovery must receive the same graph as before optimization.
    np.testing.assert_array_equal(np.asarray(nodes), np.asarray(old_nodes))
    np.testing.assert_array_equal(np.asarray(edges), np.asarray(old_edges))
    test.assertTrue(all(grid[int(p[1]), int(p[0])] == 0 for p in nodes))
    for a, b in edges:
        test.assertTrue(current._line_is_free(grid, a, b))


def fixed_late_beliefs(count=80):
    """Bounded 80x80 late-run reveal sequence, shared by both implementations."""
    rng = np.random.default_rng(129)
    complete = np.zeros((80, 80), dtype=np.int8)
    complete[[0, -1], :] = 1
    complete[:, [0, -1]] = 1
    for boundary in (20, 40, 60):
        complete[boundary, :] = 1
        complete[:, boundary] = 1
        for doorway in (8, 28, 48, 68):
            complete[boundary, doorway:doorway+4] = 0
            complete[doorway:doorway+4, boundary] = 0
    hidden = np.flatnonzero(complete.ravel() == 0)
    hidden = rng.choice(hidden, size=count, replace=False)
    belief = complete.copy()
    belief.ravel()[hidden] = -1
    sequence = [belief.copy()]
    for index in hidden:
        belief.ravel()[index] = complete.ravel()[index]
        sequence.append(belief.copy())
    return sequence


def benchmark_incremental(count=80):
    """Compare identical fixed input snapshots; never modifies runtime data."""
    sequence = fixed_late_beliefs(count)
    report = {}
    expected = None
    for name, graph_class in (('baseline', baseline_class()), ('incremental', CellGraph)):
        graph = graph_class()
        records, durations = [], []
        for grid in sequence:
            started = time.perf_counter()
            nodes, edges = graph.build(grid)
            durations.append(time.perf_counter()-started)
            records.append((np.asarray(nodes).copy(), np.asarray(edges).copy()))
        if expected is None:
            expected = records
        else:
            for (nodes, edges), (old_nodes, old_edges) in zip(records, expected):
                np.testing.assert_array_equal(nodes, old_nodes)
                np.testing.assert_array_equal(edges, old_edges)
        report[name] = {'builds': len(sequence), 'mean_ms': float(np.mean(durations)*1000),
                        'median_ms': float(np.median(durations)*1000),
                        'p95_ms': float(np.percentile(durations, 95)*1000),
                        'last_nodes': len(nodes), 'last_edges': len(edges)}
    report['mean_speedup'] = report['baseline']['mean_ms'] / report['incremental']['mean_ms']
    return report


class IncrementalTopologyTests(unittest.TestCase):
    def setUp(self):
        self.previous = baseline_class()

    def test_random_beliefs_wall_add_remove_and_unknown_are_exact(self):
        rng = np.random.default_rng(926)
        for spacing, neighbors in ((0., 2), (1., 3), (2.5, 2), (4., 2), (5.5, 10)):
            with self.subTest(spacing=spacing, neighbors=neighbors):
                current, reference = CellGraph(spacing, neighbors), self.previous(spacing, neighbors)
                grid = rng.choice([-1, 0, 1], size=(17, 23), p=[.2, .65, .15]).astype(np.int8)
                for _ in range(45):
                    rows = rng.integers(0, grid.shape[0], 12)
                    cols = rng.integers(0, grid.shape[1], 12)
                    grid[rows, cols] = rng.choice([-1, 0, 1, 2, 3], len(rows))
                    assert_graph_equal(self, current, reference, grid)
                np.testing.assert_array_equal(current.detect_keypoints(grid),
                                              reference.detect_keypoints(grid))

    def test_parameter_shape_and_dtype_changes_reset_only_safe_caches(self):
        rng = np.random.default_rng(53)
        current, reference = CellGraph(), self.previous()
        shapes = ((9, 21), (21, 9), (0, 8), (8, 0), (1, 7), (13, 17), (9, 21))
        for index, shape in enumerate(shapes):
            grid = rng.choice([-1, 0, 1], size=shape, p=[.15, .75, .10]).astype(np.int8)
            for spacing, neighbors in ((4., 2), (2.5, 4), (0., 0), (1., 10), (-1., 1), (4., 2)):
                current.min_node_distance = reference.min_node_distance = spacing
                current.neighbors = reference.neighbors = neighbors
                for converted in (grid, grid.astype(np.float64), np.asfortranarray(grid.astype(np.int16)),
                                  grid[:, ::-1]):
                    with self.subTest(shape=shape, spacing=spacing, neighbors=neighbors,
                                      dtype=converted.dtype):
                        assert_graph_equal(self, current, reference, converted)

    def test_stable_keypoints_revalidate_changed_edge_cells_without_resampling(self):
        grid = np.ones((9, 21), dtype=np.int8)
        grid[:, :7] = 0
        grid[:, 14:] = 0
        grid[4, 7:14] = 0
        current, reference = CellGraph(4, 10), self.previous(4, 10)
        assert_graph_equal(self, current, reference, grid)
        original_nodes = current.nodes
        original_mask = current._keypoint_mask.copy()
        original_edges = np.asarray(current.edges).copy()
        with patch.object(current, '_filter_keypoints', side_effect=AssertionError('nodes rebuilt')), \
                patch.object(current, '_prepare_candidates', side_effect=AssertionError('candidates rebuilt')), \
                patch.object(current, '_line_cells', side_effect=AssertionError('edge resampled')):
            for value in (1, 0, -1, 0, 2, 0):
                grid[4, 10] = value
                np.testing.assert_array_equal(current._keypoints(grid == 0), original_mask)
                assert_graph_equal(self, current, reference, grid)
                self.assertIs(current.nodes, original_nodes)
                if value:
                    self.assertLess(len(current.edges), len(original_edges))
                else:
                    np.testing.assert_array_equal(current.edges, original_edges)

    def test_unknown_to_obstacle_never_opens_edges_or_rebuilds_same_free_graph(self):
        grid = np.zeros((15, 15), dtype=np.int8)
        grid[7, 7] = -1
        current, reference = CellGraph(), self.previous()
        assert_graph_equal(self, current, reference, grid)
        nodes, edges = current.nodes, current.edges
        with patch.object(current, '_filter_keypoints', side_effect=AssertionError('nodes rebuilt')), \
                patch.object(current, '_prepare_candidates', side_effect=AssertionError('candidates rebuilt')), \
                patch.object(current, '_update_candidate_occupancy', side_effect=AssertionError('edges rechecked')):
            for value in (1, 2, 3, -1):
                grid[7, 7] = value
                assert_graph_equal(self, current, reference, grid)
                self.assertIs(current.nodes, nodes)
                self.assertIs(current.edges, edges)

    def test_tied_nearest_nodes_retain_baseline_order_and_edge_orientation(self):
        for spacing in (1., 2., 4., 4.5):
            for neighbors in (1, 2, 3, 8, 9, 500):
                grid = np.zeros((13, 13), dtype=np.int8)
                current, reference = CellGraph(spacing, neighbors), self.previous(spacing, neighbors)
                assert_graph_equal(self, current, reference, grid)
                grid[6, :] = 1
                grid[6, 4:9] = 0
                assert_graph_equal(self, current, reference, grid)

    def test_public_float_node_helpers_still_read_current_grid(self):
        current, reference = CellGraph(1.5, 3), self.previous(1.5, 3)
        nodes = [np.array(p, dtype=float) for p in
                 ([1.2, 1.7], [1.2, 1.7], [2.8, 2.2], [6.1, 1.5], [3.1, 4.5])]
        np.testing.assert_array_equal(current.filter_nodes(nodes), reference.filter_nodes(nodes))
        grid = np.zeros((8, 8), dtype=np.int8)
        for value in (0, 1, -1, 0):
            grid[2:4, 3] = value
            np.testing.assert_array_equal(current.build_edges(nodes, grid),
                                          reference.build_edges(nodes, grid))
        np.testing.assert_array_equal(current.build_edges(nodes), reference.build_edges(nodes))

    def test_fixed_80_by_80_late_scan_sequence_matches_every_snapshot(self):
        current, reference = CellGraph(), self.previous()
        for grid in fixed_late_beliefs(35):
            assert_graph_equal(self, current, reference, grid)


if __name__ == '__main__':
    unittest.main()
