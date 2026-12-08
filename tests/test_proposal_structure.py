"""Structure and stage guarantees for the report-aligned online pipeline."""
import unittest
from unittest.mock import patch
from collections import deque

import numpy as np

from stage import StageDetector
from topology_graph import CellGraph


class SkeletonStructureTests(unittest.TestCase):
    def assert_safe_chains(self, graph, grid):
        self.assertEqual(len(graph.edges), len(graph.edge_paths))
        for (a, b), path in zip(graph.edges, graph.edge_paths):
            np.testing.assert_array_equal(path[0], a)
            np.testing.assert_array_equal(path[-1], b)
            x, y = path.astype(int).T
            self.assertTrue(np.all(grid[y, x] == 0))
            self.assertTrue(np.all(np.abs(np.diff(path, axis=0)).sum(axis=1) == 1))

    def test_single_cell_corridor_compresses_to_two_endpoints(self):
        grid = np.ones((9, 25), np.int8)
        grid[4, 2:23] = 0
        graph = CellGraph()
        nodes, edges = graph.build(grid)
        self.assertEqual(len(nodes), 2)
        self.assertEqual(len(edges), 1)
        self.assertEqual(graph.node_kinds, ['endpoint', 'endpoint'])
        self.assertEqual(len(graph.edge_paths[0]), 21)
        self.assert_safe_chains(graph, grid)

    def test_l_bend_is_chain_not_false_junction_or_straight_shortcut(self):
        grid = np.ones((13, 13), np.int8)
        grid[2:10, 3] = 0
        grid[9, 3:11] = 0
        graph = CellGraph()
        graph.build(grid)
        self.assertEqual(len(graph.nodes), 2)
        self.assertEqual(graph.snapshot['junction_count'], 0)
        self.assertEqual(len(graph.edges), 1)
        self.assertFalse(graph._line_is_free(grid, *graph.edges[0]))
        self.assert_safe_chains(graph, grid)

    def test_t_junction_and_endpoints_describe_corridor_connections(self):
        grid = np.ones((17, 19), np.int8)
        grid[4, 2:17] = 0
        grid[4:15, 9] = 0
        graph = CellGraph()
        graph.build(grid)
        self.assertEqual(graph.snapshot['junction_count'], 1)
        self.assertEqual(graph.snapshot['endpoint_count'], 3)
        self.assertEqual(len(graph.edges), 3)
        self.assert_safe_chains(graph, grid)

    def test_wide_t_corridors_are_thinned_and_remain_connected(self):
        grid = np.ones((27, 27), np.int8)
        grid[3:8, 2:25] = 0
        grid[6:25, 11:16] = 0
        graph = CellGraph()
        graph.build(grid)
        self.assertEqual(graph.snapshot['junction_count'], 1)
        self.assertEqual(graph.snapshot['endpoint_count'], 3)
        self.assertEqual(len(graph.edges), 3)
        self.assertLess(int(graph.skeleton.sum()), int((grid == 0).sum()))
        self.assert_safe_chains(graph, grid)

    def test_cycle_is_preserved_as_two_distinct_routes(self):
        grid = np.ones((13, 13), np.int8)
        grid[2, 2:11] = grid[10, 2:11] = 0
        grid[2:11, 2] = grid[2:11, 10] = 0
        graph = CellGraph()
        graph.build(grid)
        self.assertEqual(graph.node_kinds, ['cycle', 'cycle'])
        self.assertEqual(len(graph.edges), 2)
        self.assertNotEqual(graph.edge_ids[0], graph.edge_ids[1])
        self.assert_safe_chains(graph, grid)

    def test_new_blockage_removes_connection_even_with_same_component_count(self):
        grid = np.ones((11, 23), np.int8)
        grid[5, 2:21] = 0
        graph = CellGraph()
        graph.build(grid)
        old_edge = graph.edge_ids[0]
        grid[5, 11] = 1
        graph.build(grid)
        self.assertGreater(graph.snapshot['edge_removed'], 0)
        self.assertGreater(graph.snapshot['node_added'], 0)
        self.assertNotIn(old_edge, graph.edge_ids)
        self.assertEqual(len(graph.edges), 2)
        self.assert_safe_chains(graph, grid)

    def test_unobserved_and_obstacle_changes_never_create_free_connections(self):
        grid = np.ones((7, 13), np.int8)
        grid[3, 1:12] = 0
        grid[3, 6] = -1
        graph = CellGraph()
        graph.build(grid)
        previous_revision = graph.revision
        previous_nodes, previous_edges = graph.nodes, graph.edges
        with patch.object(graph, '_thin', side_effect=AssertionError('unchanged free graph rebuilt')):
            for value in (1, 2, 3, -1):
                grid[3, 6] = value
                graph.build(grid)
                self.assertIs(graph.nodes, previous_nodes)
                self.assertIs(graph.edges, previous_edges)
                self.assertEqual(graph.revision, previous_revision)

    def test_small_endpoint_extension_matches_persistent_identity(self):
        grid = np.ones((9, 21), np.int8)
        grid[4, 2:17] = 0
        graph = CellGraph()
        graph.build(grid)
        ids, edge_ids = graph.node_ids[:], graph.edge_ids[:]
        grid[4, 17] = 0
        graph.build(grid)
        self.assertEqual(graph.node_ids, ids)
        self.assertEqual(graph.edge_ids, edge_ids)
        self.assertEqual(graph.snapshot['change_count'], 0)
        self.assertEqual(graph.snapshot['matched_nodes'], 2)

    def test_diagonally_touching_rooms_are_not_connected_through_obstacles(self):
        grid = np.ones((12, 12), np.int8)
        grid[1:5, 1:5] = 0
        grid[5:10, 5:10] = 0
        graph = CellGraph()
        graph.build(grid)
        self.assert_safe_chains(graph, grid)
        for a, b in graph.edges:
            self.assertEqual(bool(a[0] < 5), bool(b[0] < 5))

    def test_empty_or_single_cell_regions_stay_valid(self):
        for shape in ((0, 7), (7, 0), (1, 1), (2, 2), (1, 8), (8, 1)):
            graph = CellGraph()
            grid = np.zeros(shape, np.int8)
            graph.build(grid)
            self.assert_safe_chains(graph, grid)
            if grid.size:
                self.assertGreaterEqual(len(graph.nodes), 1)

    def test_small_room_is_not_erased_next_to_an_unconnected_diagonal_room(self):
        grid = np.ones((12, 12), np.int8)
        grid[1:3, 1:3] = 0
        grid[3:9, 3:9] = 0
        graph = CellGraph()
        graph.build(grid)
        self.assertTrue(any(p[0] < 3 and p[1] < 3 for p in graph.nodes))
        self.assertTrue(any(p[0] >= 3 and p[1] >= 3 for p in graph.nodes))
        self.assert_safe_chains(graph, grid)

    def test_node_identity_never_moves_across_a_wall(self):
        grid = np.ones((9, 12), np.int8)
        grid[2, 2:10] = 0
        graph = CellGraph(match_distance=4)
        graph.build(grid)
        previous = set(graph.node_ids)
        grid[2, 2:10] = 1
        grid[4, 2:10] = 0
        graph.build(grid)
        self.assertFalse(previous.intersection(graph.node_ids))
        self.assertEqual(graph.snapshot['node_removed'], 2)
        self.assertEqual(graph.snapshot['node_added'], 2)

    def test_random_beliefs_preserve_known_free_component_connectivity(self):
        rng = np.random.default_rng(2026)
        for _ in range(15):
            grid = rng.choice([0, 1, -1], size=(15, 15), p=[.62, .2, .18]).astype(np.int8)
            remaining = set(map(tuple, np.argwhere(grid == 0)))
            free_components = []
            while remaining:
                first = remaining.pop()
                queue, component = deque([first]), {first}
                while queue:
                    y, x = queue.popleft()
                    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        q = (y+dy, x+dx)
                        if q in remaining:
                            remaining.remove(q)
                            component.add(q)
                            queue.append(q)
                free_components.append(component)
            graph = CellGraph()
            graph.build(grid)
            self.assert_safe_chains(graph, grid)
            points = {tuple(p[::-1].astype(int)) for p in graph.nodes}
            self.assertTrue(all(points.intersection(c) for c in free_components))
            adjacency = {i: set() for i in graph.node_ids}
            for a, b, _ in graph.edge_ids:
                adjacency[a].add(b)
                adjacency[b].add(a)
            remaining, count = set(adjacency), 0
            while remaining:
                queue = deque([remaining.pop()])
                count += 1
                while queue:
                    for p in adjacency[queue.popleft()]:
                        if p in remaining:
                            remaining.remove(p)
                            queue.append(p)
            self.assertEqual(count, len(free_components))


class OnlineStageTests(unittest.TestCase):
    @staticmethod
    def snapshot(total=0, junctions=1, revision=1):
        return {'total_changes': total, 'junction_count': junctions, 'revision': revision}

    def make_detector(self):
        return StageDetector(window=5, hysteresis=2, warmup_steps=1,
                             stable_junction_steps=2, low_new_cells=0.2)

    def advance(self, detector, t, new=0, gain=0, total=0, junctions=1, **kwargs):
        return detector.update([3, 3], [np.array([3, 3])], .1, [3, 3],
                               timestep=t, new_cells=new, frontier_count=2,
                               best_information_gain=gain,
                               topology_snapshot=self.snapshot(total, junctions), **kwargs)

    def test_goal_distance_never_controls_stage(self):
        near, far = self.make_detector(), self.make_detector()
        for t in range(15):
            evidence = dict(timestep=t, new_cells=4, frontier_count=5,
                            best_information_gain=50, topology_snapshot=self.snapshot())
            a = near.update([0, 0], [], .05, [0, 0], **evidence)
            b = far.update([0, 0], [], .05, [1000, 1000], **evidence)
            self.assertEqual(a, b)
            self.assertNotEqual(a, 3)

    def test_stability_window_and_hysteresis_both_required(self):
        detector = self.make_detector()
        for t in range(5):
            self.assertNotEqual(self.advance(detector, t), 3)
        self.assertEqual(self.advance(detector, 5), 3)
        self.assertEqual(detector.transitions[-1]['reason'],
                         'stable_information_and_topology_no_valuable_frontier')

    def test_high_gain_blocks_stage_three_even_when_coverage_stagnates(self):
        detector = self.make_detector()
        for t in range(20):
            self.assertNotEqual(self.advance(detector, t, gain=40), 3)

    def test_changed_edges_with_constant_node_count_block_completion(self):
        detector = self.make_detector()
        for t in range(20):
            self.assertNotEqual(self.advance(detector, t, total=t), 3)

    def test_completed_label_reopens_when_new_structure_appears(self):
        detector = self.make_detector()
        for t in range(6):
            self.advance(detector, t)
        self.assertEqual(detector.stage, 3)
        self.assertEqual(self.advance(detector, 6, total=1), 2)
        self.assertEqual(detector.transitions[-1]['reason'], 'new_online_structure_or_information')

    def test_completed_label_reopens_for_new_valuable_frontier(self):
        detector = self.make_detector()
        for t in range(6):
            self.advance(detector, t)
        self.assertNotEqual(self.advance(detector, 6, gain=40), 3)

    def test_navigation_and_external_completion_do_not_bypass_window(self):
        detector = self.make_detector()
        for t in range(4):
            self.assertNotEqual(self.advance(detector, t, navigating=True,
                                            exploration_finished=True), 3)

    def test_external_completion_cannot_override_new_high_gain_evidence(self):
        detector = self.make_detector()
        for t in range(15):
            self.assertNotEqual(self.advance(detector, t, gain=40,
                                            exploration_finished=True), 3)

    def test_missing_topology_evidence_cannot_certify_completion(self):
        detector = self.make_detector()
        for t in range(15):
            stage = detector.update([3, 3], [], .6, timestep=t, new_cells=0,
                                    frontier_count=0, best_information_gain=0)
            self.assertNotEqual(stage, 3)

    def test_duplicate_frame_does_not_advance_window_or_transitions(self):
        detector = self.make_detector()
        self.advance(detector, 0)
        for _ in range(15):
            self.advance(detector, 0)
        self.assertEqual(len(detector.history), 1)
        self.assertEqual(detector.stage, 0)
        self.assertEqual(detector.transitions, [])

    def test_unchanged_snapshot_change_event_is_counted_only_once(self):
        detector = self.make_detector()
        for t in range(7):
            self.advance(detector, t, total=10)
        self.assertEqual(detector.stage, 3)
        self.assertEqual(detector.diagnostics['window_topology_changes'], 0)

    def test_legacy_signature_remains_usable_but_never_infers_completion(self):
        detector = self.make_detector()
        for _ in range(20):
            self.assertNotEqual(detector.update([0, 0], [], .9, [0, 0]), 3)


if __name__ == '__main__':
    unittest.main()
