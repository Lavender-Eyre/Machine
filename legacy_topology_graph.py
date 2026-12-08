"""Exact greedy cell graph with incremental known-free and edge updates."""
import numpy as np


class CellGraph:
    def __init__(self, min_node_distance=4.0, neighbors=2):
        self.nodes, self.edges = [], []
        self.min_node_distance = float(min_node_distance)
        self.neighbors = int(neighbors)
        self._signature = None
        self._edge_cells = {}
        self._free = self._keypoint_mask = None
        self._node_spacing = self._edge_neighbors = None
        self._node_points = np.empty((0, 2), dtype=float)
        self._candidates = []
        self._sample_cells = np.empty(0, dtype=np.intp)
        self._sample_owners = np.empty(0, dtype=np.intp)
        self._blocked_samples = np.empty(0, dtype=np.int64)
        self._disk_spacing, self._exclusion_disk = None, None

    def _filter_grid_nodes(self, nodes, shape):
        """Exact same greedy order/spacing, using a grid exclusion disk.

        Keypoints from detect_keypoints are integer cell centers. Marking a
        disk after accepting one avoids repeated neighbor-bin lookups for
        every rejected point on every scan. General float filter_nodes stays
        available for callers that do not provide grid keypoints.
        """
        spacing = self.min_node_distance
        if spacing <= 0:
            return nodes
        radius = int(np.ceil(spacing))
        yy, xx = np.mgrid[-radius:radius+1, -radius:radius+1]
        disk = xx*xx+yy*yy < spacing*spacing
        allowed = np.ones(shape, dtype=bool)
        h, w = shape
        result = []
        for point in nodes:
            x, y = int(point[0]), int(point[1])
            if not allowed[y,x]:
                continue
            result.append(point)
            x0, x1 = max(0,x-radius), min(w,x+radius+1)
            y0, y1 = max(0,y-radius), min(h,y+radius+1)
            allowed[y0:y1,x0:x1] &= ~disk[y0-y+radius:y1-y+radius,
                                         x0-x+radius:x1-x+radius]
        return result

    def _cached_line_is_free(self, grid, a, b):
        # Preserve interpolation direction, including np.rint tie behavior.
        cells = self._line_cells(a, b)
        x, y = cells[:,0], cells[:,1]
        h, w = grid.shape
        # Only sample geometry is cached. Occupancy is checked against the
        # current map every time, so new obstacles still remove graph edges.
        return bool(np.all((x >= 0) & (x < w) & (y >= 0) & (y < h)) and
                    np.all(grid[y,x] == 0))

    def _line_cells(self, a, b):
        key = (tuple(a), tuple(b))
        cells = self._edge_cells.get(key)
        if cells is None:
            points = np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b-a)*2))+1))
            cells = np.rint(points).astype(int)
            self._edge_cells[key] = cells
        return cells

    @staticmethod
    def is_free(grid, x, y):
        h, w = grid.shape
        return 0 <= x < w and 0 <= y < h and grid[y, x] == 0

    def neighbor_count(self, grid, x, y):
        return sum(self.is_free(grid, x+dx, y+dy)
                   for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)))

    def detect_keypoints(self, grid):
        free = np.asarray(grid) == 0
        return [p.astype(float) for p in np.argwhere(self._keypoints(free))[:, ::-1]]

    @staticmethod
    def _keypoints(free):
        padded = np.pad(free, 1)
        count = (padded[:-2, 1:-1].astype(np.int8)+padded[2:, 1:-1]+
                 padded[1:-1, :-2]+padded[1:-1, 2:])
        return free & (count >= 3)

    def _filter_keypoints(self, mask):
        """Greedy row-major selection without allocating rejected points.

        The exclusion disk and strict distance comparison match
        ``_filter_grid_nodes(detect_keypoints(...))`` exactly. Only accepted
        cells become float coordinate arrays.
        """
        spacing = self.min_node_distance
        if spacing <= 0:
            return [p.astype(float) for p in np.argwhere(mask)[:, ::-1]]
        radius = int(np.ceil(spacing))
        if self._disk_spacing != spacing:
            yy, xx = np.mgrid[-radius:radius+1, -radius:radius+1]
            self._exclusion_disk = xx*xx+yy*yy < spacing*spacing
            self._disk_spacing = spacing
        disk = self._exclusion_disk
        allowed = mask.copy()
        h, w = mask.shape
        result = []
        for y in range(h):
            # Earlier rows have already excluded most candidates in this row.
            for x in np.flatnonzero(allowed[y]):
                if not allowed[y, x]:
                    continue
                result.append(np.array([x, y], dtype=float))
                x0, x1 = max(0, x-radius), min(w, x+radius+1)
                y0, y1 = max(0, y-radius), min(h, y+radius+1)
                allowed[y0:y1, x0:x1] &= ~disk[y0-y+radius:y1-y+radius,
                                             x0-x+radius:x1-x+radius]
        return result

    @staticmethod
    def _nearest_grid_nodes(points, k):
        distance = np.sum((points[:, None, :]-points[None, :, :])**2, axis=2)
        np.fill_diagonal(distance, np.inf)
        k = min(k, len(points)-1)
        if k > 8:
            return np.argsort(distance, axis=1, kind='stable')[:, :k]
        # For the usual two neighbors, repeated minima avoid sorting the
        # entire matrix. argmin's first-index tie rule equals stable argsort.
        nearest = np.empty((len(points), k), dtype=np.intp)
        rows = np.arange(len(points))
        for column in range(k):
            adjacent = np.argmin(distance, axis=1)
            nearest[:, column] = adjacent
            distance[rows, adjacent] = np.inf
        return nearest

    def _prepare_candidates(self, free, k):
        """Sample each directed candidate once, preserving baseline order."""
        self._candidates = []
        self._sample_cells = np.empty(0, dtype=np.intp)
        self._sample_owners = np.empty(0, dtype=np.intp)
        self._blocked_samples = np.empty(0, dtype=np.int64)
        if len(self.nodes) < 2 or k <= 0:
            return
        points = self._node_points
        nearest = self._nearest_grid_nodes(points, k)
        samples = []
        for i, adjacent in enumerate(nearest):
            for j in adjacent:
                j = int(j)
                self._candidates.append((i, j, (min(i, j), max(i, j))))
                cells = self._line_cells(points[i], points[j])
                # Endpoints are in-bounds integer grid keypoints; every
                # interpolated/rounded sample lies within their bounding box.
                samples.append(cells[:, 1]*free.shape[1]+cells[:, 0])
        lengths = np.fromiter((len(cells) for cells in samples), dtype=np.intp)
        self._sample_cells = np.concatenate(samples)
        self._sample_owners = np.repeat(np.arange(len(samples)), lengths)
        starts = np.r_[0, np.cumsum(lengths)[:-1]]
        self._blocked_samples = np.add.reduceat(
            (~free.ravel()[self._sample_cells]).astype(np.int64), starts)

    def _update_candidate_occupancy(self, free, changed):
        """Only changed sampled cells can alter a candidate's validity."""
        touched = changed.ravel()[self._sample_cells]
        if not np.any(touched):
            return False
        owners = self._sample_owners[touched]
        cells = self._sample_cells[touched]
        was_free = self._blocked_samples == 0
        # Repeated samples are deliberate: incrementing every occurrence
        # preserves the exact all-samples-free predicate in both directions.
        delta = (self._free.ravel()[cells].astype(np.int8)
                 - free.ravel()[cells].astype(np.int8))
        np.add.at(self._blocked_samples, owners, delta)
        return bool(np.any(was_free != (self._blocked_samples == 0)))

    def _candidate_edges(self):
        edges, added = [], set()
        for (i, j, key), blocked in zip(self._candidates, self._blocked_samples):
            if key in added or blocked:
                continue
            # Do not deduplicate failed directions: rint(np.linspace(a,b))
            # must retain the same direction/tie behavior as the original.
            edges.append((self._node_points[i].copy(), self._node_points[j].copy()))
            added.add(key)
        return edges

    def filter_nodes(self, nodes, min_dist=None):
        spacing = self.min_node_distance if min_dist is None else float(min_dist)
        result, bins = [], {}
        for node in nodes:
            p = np.asarray(node, float)
            if p.shape != (2,) or not np.all(np.isfinite(p)):
                continue
            if spacing <= 0:
                result.append(p)
                continue
            bx, by = np.floor(p/spacing).astype(int)
            nearby = (q for dx in (-1,0,1) for dy in (-1,0,1)
                      for q in bins.get((bx+dx, by+dy), ()))
            if any((p[0]-q[0])**2+(p[1]-q[1])**2 < spacing**2 for q in nearby):
                continue
            result.append(p)
            bins.setdefault((bx, by), []).append(p)
        return result

    @staticmethod
    def _line_is_free(grid, a, b):
        points = np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b-a)*2))+1))
        cells = np.rint(points).astype(int)
        x, y = cells[:, 0], cells[:, 1]
        h, w = grid.shape
        return bool(np.all((x >= 0) & (x < w) & (y >= 0) & (y < h)) and
                    np.all(grid[y, x] == 0))

    def build_edges(self, nodes, grid=None, k=None):
        k = self.neighbors if k is None else int(k)
        if len(nodes) < 2 or k <= 0:
            return []
        points = np.asarray(nodes, float)
        distance = np.sum((points[:,None,:]-points[None,:,:])**2, axis=2)
        np.fill_diagonal(distance, np.inf)
        nearest = np.argsort(distance, axis=1, kind='stable')[:, :min(k, len(points)-1)]
        edges, added = [], set()
        for i, adjacent in enumerate(nearest):
            for j in adjacent:
                key = (min(i,j), max(i,j))
                if key in added:
                    continue
                if grid is None or self._cached_line_is_free(grid, points[i], points[j]):
                    edges.append((points[i].copy(), points[j].copy()))
                    added.add(key)
        return edges

    def build(self, grid):
        grid = np.asarray(grid)
        if grid.ndim != 2:
            raise ValueError('grid must be a 2-D array')
        free = grid == 0
        shape_changed = self._free is None or self._free.shape != free.shape
        spacing_changed = self._node_spacing != self.min_node_distance
        k = self.neighbors
        neighbors_changed = self._edge_neighbors != k
        changed = None if shape_changed else free != self._free
        if (not shape_changed and not spacing_changed and not neighbors_changed
                and not np.any(changed)):
            return self.nodes, self.edges
        mask = self._keypoints(free)
        nodes_changed = shape_changed
        if (shape_changed or spacing_changed
                or not np.array_equal(mask, self._keypoint_mask)):
            nodes = self._filter_keypoints(mask)
            points = np.asarray(nodes, dtype=float).reshape(-1, 2)
            nodes_changed = nodes_changed or not np.array_equal(points, self._node_points)
            if nodes_changed:
                self.nodes, self._node_points = nodes, points
        if nodes_changed or neighbors_changed:
            self._prepare_candidates(free, k)
            self.edges = self._candidate_edges()
        elif self._update_candidate_occupancy(free, changed):
            self.edges = self._candidate_edges()
        self._free, self._keypoint_mask = free, mask
        self._node_spacing, self._edge_neighbors = self.min_node_distance, k
        return self.nodes, self.edges
