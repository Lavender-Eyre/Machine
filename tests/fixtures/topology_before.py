"""Same greedy cell graph, with spatial indexing and map-change caching."""
import numpy as np


class CellGraph:
    def __init__(self, min_node_distance=4.0, neighbors=2):
        self.nodes, self.edges = [], []
        self.min_node_distance = float(min_node_distance)
        self.neighbors = int(neighbors)
        self._signature = None
        self._edge_cells = {}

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
        key = (tuple(a), tuple(b))
        cells = self._edge_cells.get(key)
        if cells is None:
            points = np.linspace(a, b, max(2, int(np.ceil(np.linalg.norm(b-a)*2))+1))
            cells = np.rint(points).astype(int)
            self._edge_cells[key] = cells
        x, y = cells[:,0], cells[:,1]
        h, w = grid.shape
        # Only sample geometry is cached. Occupancy is checked against the
        # current map every time, so new obstacles still remove graph edges.
        return bool(np.all((x >= 0) & (x < w) & (y >= 0) & (y < h)) and
                    np.all(grid[y,x] == 0))

    @staticmethod
    def is_free(grid, x, y):
        h, w = grid.shape
        return 0 <= x < w and 0 <= y < h and grid[y, x] == 0

    def neighbor_count(self, grid, x, y):
        return sum(self.is_free(grid, x+dx, y+dy)
                   for dx, dy in ((1,0),(-1,0),(0,1),(0,-1)))

    def detect_keypoints(self, grid):
        free = np.asarray(grid) == 0
        padded = np.pad(free, 1)
        count = (padded[:-2, 1:-1].astype(np.int8)+padded[2:, 1:-1]+
                 padded[1:-1, :-2]+padded[1:-1, 2:])
        return [p.astype(float) for p in np.argwhere(free & (count >= 3))[:, ::-1]]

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
        signature = (grid.shape, grid.dtype.str, grid.tobytes(),
                     self.min_node_distance, self.neighbors)
        if signature != self._signature:
            self.nodes = self._filter_grid_nodes(self.detect_keypoints(grid), grid.shape)
            self.edges = self.build_edges(self.nodes, grid)
            self._signature = signature
        return self.nodes, self.edges
