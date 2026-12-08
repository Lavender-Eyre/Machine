"""Online skeleton graph of confirmed free space, with persistent node IDs.

Vertices describe structure, not navigation targets. Edges are compressed
skeleton chains and may bend: ``edge_paths`` stores their known-free geometry.
``build`` retains the historic (nodes, edges) interface. No true map is used.
"""
from collections import deque

import numpy as np

from legacy_topology_graph import CellGraph as LegacyCellGraph


class CellGraph:
    def __init__(self, min_node_distance=4.0, neighbors=2, match_distance=None):
        # Compatibility options. Essential junctions/endpoints are no longer
        # deleted by spacing or nearest-neighbor filtering.
        self.min_node_distance = float(min_node_distance)
        self.neighbors = int(neighbors)
        self.match_distance = float(max(2.0, min_node_distance)
                                    if match_distance is None else match_distance)
        self.nodes, self.edges, self.edge_paths = [], [], []
        self.node_ids, self.node_kinds, self.edge_ids = [], [], []
        self.skeleton = None
        self._free = None
        self._next_id = 0
        self.revision = 0
        self.structure_change_total = 0
        self.snapshot = self._snapshot(0, 0, 0, 0, 0)

    def _snapshot(self, node_added, node_removed, edge_added, edge_removed, matched):
        return {
            'revision': self.revision,
            'node_count': len(self.nodes), 'edge_count': len(self.edges),
            'junction_count': self.node_kinds.count('junction'),
            'endpoint_count': self.node_kinds.count('endpoint'),
            'node_added': int(node_added), 'node_removed': int(node_removed),
            'edge_added': int(edge_added), 'edge_removed': int(edge_removed),
            'matched_nodes': int(matched),
            'change_count': int(node_added + node_removed + edge_added + edge_removed),
            'total_changes': int(self.structure_change_total),
        }

    @staticmethod
    def _thin(free):
        """Vectorized Zhang--Suen thinning, without an image-library dependency."""
        image = np.pad(np.asarray(free, bool), 1)
        if not image.any():
            return image[1:-1, 1:-1].copy()
        count = np.empty(free.shape, dtype=np.uint8)
        transitions = np.empty(free.shape, dtype=np.uint8)
        while True:
            removed = False
            for phase in (0, 1):
                p = (image[:-2, 1:-1], image[:-2, 2:], image[1:-1, 2:],
                     image[2:, 2:], image[2:, 1:-1], image[2:, :-2],
                     image[1:-1, :-2], image[:-2, :-2])
                count.fill(0)
                transitions.fill(0)
                for i, q in enumerate(p):
                    np.add(count, q, out=count)
                    np.add(transitions, ~q & p[(i+1) % 8], out=transitions)
                if phase == 0:
                    preserve = (p[0] & p[2] & p[4]) | (p[2] & p[4] & p[6])
                else:
                    preserve = (p[0] & p[2] & p[6]) | (p[0] & p[4] & p[6])
                erase = (image[1:-1, 1:-1] & (count >= 2) & (count <= 6)
                         & (transitions == 1) & ~preserve)
                # Parallel thinning can otherwise erase an isolated 2x2
                # region entirely. Keep a deterministic anchor in every
                # all-erased square so small known-free regions survive.
                squares = (erase[:-1, :-1] & erase[1:, :-1] &
                           erase[:-1, 1:] & erase[1:, 1:])
                erase[:-1, :-1][squares] = False
                if erase.any():
                    image[1:-1, 1:-1][erase] = False
                    removed = True
            if not removed:
                return image[1:-1, 1:-1].copy()

    @staticmethod
    def _adjacency(skeleton, free):
        # Native integer tuples avoid thousands of NumPy scalar operations
        # while constructing the pixel graph; ordering and geometry are equal.
        cells = set(map(tuple, np.argwhere(skeleton).tolist()))
        adjacency = {p: [] for p in cells}
        h, w = free.shape
        for y, x in cells:
            for dy, dx in ((-1, 0), (0, -1), (0, 1), (1, 0),
                           (-1, -1), (-1, 1), (1, -1), (1, 1)):
                q = (y+dy, x+dx)
                if q not in cells:
                    continue
                if dy and dx:
                    # Avoid triangles at bends. A thinned diagonal must have
                    # a confirmed-free bridge, expanded in edge_paths below.
                    if (y+dy, x) in cells or (y, x+dx) in cells:
                        continue
                    if not ((0 <= y+dy < h and free[y+dy, x]) or
                            (0 <= x+dx < w and free[y, x+dx])):
                        continue
                adjacency[(y, x)].append(q)
            adjacency[(y, x)].sort()
        return adjacency

    @staticmethod
    def _components(cells, adjacency):
        remaining = set(cells)
        groups = []
        while remaining:
            first = min(remaining)
            remaining.remove(first)
            todo, group = [first], []
            while todo:
                p = todo.pop()
                group.append(p)
                for q in adjacency[p]:
                    if q in remaining:
                        remaining.remove(q)
                        todo.append(q)
            groups.append(sorted(group))
        return groups

    @staticmethod
    def _within_group(a, b, group, adjacency):
        if a == b:
            return [a]
        parent, todo = {a: None}, deque([a])
        while todo:
            p = todo.popleft()
            for q in adjacency[p]:
                if q not in group or q in parent:
                    continue
                parent[q] = p
                if q == b:
                    route = [q]
                    while parent[route[-1]] is not None:
                        route.append(parent[route[-1]])
                    return route[::-1]
                todo.append(q)
        raise RuntimeError('Disconnected skeleton node group')

    @staticmethod
    def _expand_diagonals(path, free):
        """Expand thinning shortcuts to four-connected known-free cells."""
        if not path:
            return np.empty((0, 2), float)
        result = [path[0]]
        for p, q in zip(path, path[1:]):
            if p[0] != q[0] and p[1] != q[1]:
                bridge = (q[0], p[1])
                if not free[bridge]:
                    bridge = (p[0], q[1])
                result.append(bridge)
            result.append(q)
        return np.asarray(result, dtype=float)[:, ::-1]

    def _compress(self, skeleton, free):
        adjacency = self._adjacency(skeleton, free)
        junctions = {p for p, adjacent in adjacency.items() if len(adjacent) >= 3}
        groups = self._components(junctions, adjacency)
        kinds = ['junction'] * len(groups)
        for p in sorted(adjacency):
            if len(adjacency[p]) <= 1:
                groups.append([p])
                kinds.append('endpoint' if adjacency[p] else 'region')
        assigned = {p for group in groups for p in group}
        for component in self._components(adjacency, adjacency):
            if any(p in assigned for p in component):
                continue
            # A pure degree-two loop needs two anchors and two parallel edges.
            first = component[0]
            queue, distances = deque([first]), {first: 0}
            while queue:
                p = queue.popleft()
                for q in adjacency[p]:
                    if q not in distances:
                        distances[q] = distances[p] + 1
                        queue.append(q)
            far = max(distances, key=lambda p: (distances[p], p))
            groups.extend(([first], [far]))
            kinds.extend(('cycle', 'cycle'))
        order = sorted(range(len(groups)), key=lambda i: min(groups[i]))
        groups, kinds = [groups[i] for i in order], [kinds[i] for i in order]
        representatives = []
        for group in groups:
            if len(group) == 1:
                representatives.append(group[0])
                continue
            center = np.mean(group, axis=0)
            # Groups are lexicographically sorted, so first argmin retains
            # the previous deterministic coordinate tie-break.
            distance = np.sum((np.asarray(group)-center)**2, axis=1)
            representatives.append(group[int(np.argmin(distance))])
        owner = {p: i for i, group in enumerate(groups) for p in group}
        group_sets = [set(group) for group in groups]
        touched, chains = set(), []
        for i, group in enumerate(groups):
            for p in group:
                for q in adjacency[p]:
                    key = tuple(sorted((p, q)))
                    if owner.get(q) == i or key in touched:
                        continue
                    trace, previous, current = [p, q], p, q
                    touched.add(key)
                    while current not in owner:
                        choices = [r for r in adjacency[current] if r != previous]
                        if len(choices) != 1:
                            raise RuntimeError('Unassigned skeleton critical cell')
                        nxt = choices[0]
                        touched.add(tuple(sorted((current, nxt))))
                        trace.append(nxt)
                        previous, current = current, nxt
                    j = owner[current]
                    prefix = self._within_group(representatives[i], p, group_sets[i], adjacency)
                    suffix = self._within_group(current, representatives[j], group_sets[j], adjacency)
                    path = self._expand_diagonals(prefix[:-1]+trace+suffix[1:], free)
                    chains.append((i, j, path))
        nodes = [np.array([p[1], p[0]], dtype=float) for p in representatives]
        return nodes, kinds, chains

    def _match_nodes(self, nodes, kinds, free):
        ids, used = [None]*len(nodes), set()
        candidates = []
        if nodes and self.nodes:
            points, previous = np.asarray(nodes), np.asarray(self.nodes)
            distances = np.sum((points[:, None, :]-previous[None, :, :])**2, axis=2)
            same_kind = np.asarray(kinds)[:, None] == np.asarray(self.node_kinds)[None, :]
            rows, columns = np.nonzero(same_kind & (distances <= self.match_distance**2))
            candidates = [(float(distances[i, j]), int(i), int(j))
                          for i, j in zip(rows, columns)]
        for distance, i, j in sorted(candidates):
            if ids[i] is None and j not in used:
                if distance == 0:
                    # New node coordinates already belong to known-free space;
                    # an unchanged position requires no sampled line check.
                    ids[i] = self.node_ids[j]
                    used.add(j)
                    continue
                # Nearby vertices on opposite sides of a wall are different
                # structures. Never transfer an identity across unknown or
                # blocked cells just because Euclidean distance is small.
                a, b = self.nodes[j], nodes[i]
                points = np.rint(np.linspace(a, b, max(2, int(np.linalg.norm(a-b)*2)+1))).astype(int)
                x, y = points.T
                h, w = free.shape
                if (np.any(x < 0) or np.any(x >= w) or np.any(y < 0) or np.any(y >= h)
                        or not np.all(free[y, x])):
                    continue
                ids[i] = self.node_ids[j]
                used.add(j)
        for i in range(len(ids)):
            if ids[i] is None:
                ids[i] = self._next_id
                self._next_id += 1
        return ids, len(used)

    def build(self, grid):
        grid = np.asarray(grid)
        if grid.ndim != 2:
            raise ValueError('grid must be a 2-D array')
        free = grid == 0
        if self._free is not None and np.array_equal(free, self._free):
            return self.nodes, self.edges
        skeleton = self._thin(free)
        nodes, kinds, chains = self._compress(skeleton, free)
        ids, matched = self._match_nodes(nodes, kinds, free)
        previous_ids, previous_edges = set(self.node_ids), set(self.edge_ids)
        edge_ids, multiplicity = [], {}
        for i, j, _ in chains:
            endpoints = tuple(sorted((ids[i], ids[j])))
            index = multiplicity.get(endpoints, 0)
            multiplicity[endpoints] = index + 1
            edge_ids.append(endpoints+(index,))
        node_added, node_removed = len(set(ids)-previous_ids), len(previous_ids-set(ids))
        edge_added = len(set(edge_ids)-previous_edges)
        edge_removed = len(previous_edges-set(edge_ids))
        self.nodes, self.node_kinds, self.node_ids = nodes, kinds, ids
        self.edges = [(nodes[i].copy(), nodes[j].copy()) for i, j, _ in chains]
        self.edge_paths = [p for _, _, p in chains]
        self.edge_ids = edge_ids
        self.skeleton, self._free = skeleton, free.copy()
        self.revision += 1
        self.structure_change_total += node_added+node_removed+edge_added+edge_removed
        self.snapshot = self._snapshot(node_added, node_removed, edge_added, edge_removed, matched)
        return self.nodes, self.edges

    def detect_keypoints(self, grid):
        free = np.asarray(grid) == 0
        return self._compress(self._thin(free), free)[0]

    @staticmethod
    def is_free(grid, x, y):
        h, w = grid.shape
        return 0 <= x < w and 0 <= y < h and grid[y, x] == 0

    def neighbor_count(self, grid, x, y):
        return sum(self.is_free(grid, x+dx, y+dy)
                   for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)))

    def filter_nodes(self, nodes, min_dist=None):
        """Legacy utility; never used to remove structural junctions."""
        spacing = self.min_node_distance if min_dist is None else float(min_dist)
        result = []
        for point in nodes:
            p = np.asarray(point, float)
            if p.shape == (2,) and np.all(np.isfinite(p)) and not any(
                    np.linalg.norm(p-q) < spacing for q in result):
                result.append(p)
        return result

    @staticmethod
    def _line_is_free(grid, a, b):
        points = np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(np.asarray(b)-a)*2))+1))
        cells = np.rint(points).astype(int)
        x, y = cells[:, 0], cells[:, 1]
        h, w = grid.shape
        return bool(np.all((x >= 0) & (x < w) & (y >= 0) & (y < h)) and
                    np.all(grid[y, x] == 0))

    def build_edges(self, nodes, grid=None, k=None):
        """Compatibility utility for arbitrary points, not skeleton extraction."""
        k = self.neighbors if k is None else int(k)
        if len(nodes) < 2 or k <= 0:
            return []
        points = np.asarray(nodes, float)
        distance = np.sum((points[:, None, :]-points[None, :, :])**2, axis=2)
        np.fill_diagonal(distance, np.inf)
        nearest = np.argsort(distance, axis=1, kind='stable')[:, :min(k, len(points)-1)]
        edges, added = [], set()
        for i, adjacent in enumerate(nearest):
            for j in adjacent:
                key = (min(i, j), max(i, j))
                if key not in added and (grid is None or self._line_is_free(grid, points[i], points[j])):
                    edges.append((points[i].copy(), points[j].copy()))
                    added.add(key)
        return edges
