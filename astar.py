"""Optimal grid A* and continuous, circular-footprint path safety.

Coordinates are cell centers. Unknown cells and every nonzero occupancy
class are forbidden, both for the robot center and its swept footprint.
"""
import heapq
import numpy as np


class AStar:
    def __init__(self, robot_radius=0.0, safety_margin=0.05):
        """Configure a disk footprint in grid-cell units.

        Zero radius preserves the historical point-robot API. A radius of
        0.2 plus the default 0.05 margin fits a one-cell-wide passage.
        Rendering size is independent of this physical planning radius.
        """
        values = np.asarray([robot_radius, safety_margin], dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError('robot_radius and safety_margin must be finite and nonnegative')
        self.robot_radius, self.safety_margin = map(float, values)

    @property
    def clearance(self):
        return self.robot_radius + self.safety_margin

    @staticmethod
    def line_is_free(start, end, grid, margin=0.05, robot_radius=0.0):
        """Check a swept disk against all unknown/occupied cell boxes.

        Cells are centered on integer coordinates, matching sensor rounding.
        Exact segment-to-box distances give rounded inflation at corners;
        expanding square boxes would reject safe diagonal corner clearance.
        Contact counts as collision. This static helper keeps the existing
        class-level API; configured planners should use ``motion_is_free``.
        """
        a, b = np.asarray(start, float), np.asarray(end, float)
        if a.shape != (2,) or b.shape != (2,) or not np.all(np.isfinite([a,b])):
            return False
        values = np.asarray([margin, robot_radius], dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError('margin and robot_radius must be finite and nonnegative')
        radius = float(values.sum())
        grid = np.asarray(grid)
        if grid.ndim != 2 or not grid.size:
            raise ValueError('grid must be a nonempty two-dimensional occupancy array')
        h, w = grid.shape
        if (np.any(np.minimum(a,b) <= -0.5+radius) or
                np.any(np.maximum(a,b) >= np.array([w,h])-0.5-radius)):
            return False
        lo = np.maximum(0, np.ceil(np.minimum(a,b)-0.5-radius).astype(int))
        hi = np.minimum([w-1,h-1], np.floor(np.maximum(a,b)+0.5+radius).astype(int))
        ys, xs = np.nonzero(grid[lo[1]:hi[1]+1, lo[0]:hi[0]+1] != 0)
        if not len(xs):
            return True
        centers = np.column_stack((xs+lo[0], ys+lo[1]))
        lower, upper = centers-0.5, centers+0.5
        enter, leave = np.zeros(len(xs)), np.ones(len(xs))
        possible = np.ones(len(xs), dtype=bool)
        delta = b-a
        for axis in (0,1):
            if abs(delta[axis]) < 1e-12:
                possible &= (a[axis] >= lower[:,axis]) & (a[axis] <= upper[:,axis])
            else:
                t0 = (lower[:,axis]-a[axis])/delta[axis]
                t1 = (upper[:,axis]-a[axis])/delta[axis]
                enter = np.maximum(enter, np.minimum(t0,t1))
                leave = np.minimum(leave, np.maximum(t0,t1))
        if np.any(possible & (enter <= leave+1e-12)):
            return False

        # For disjoint 2-D segments and boxes the closest pair includes a
        # segment endpoint or a box corner. Evaluate those features exactly.
        endpoint_distance = np.minimum(
            np.square(np.maximum(np.maximum(lower-a, a-upper), 0)).sum(axis=1),
            np.square(np.maximum(np.maximum(lower-b, b-upper), 0)).sum(axis=1))
        min_distance_sq = endpoint_distance
        length_sq = float(np.dot(delta, delta))
        if length_sq > 1e-24:
            for x_side, y_side in ((0,0), (0,1), (1,0), (1,1)):
                corner = np.column_stack(((lower,upper)[x_side][:,0],
                                          (lower,upper)[y_side][:,1]))
                t = np.clip((corner-a).dot(delta)/length_sq, 0., 1.)
                distance_sq = np.square(corner-(a+t[:,None]*delta)).sum(axis=1)
                min_distance_sq = np.minimum(min_distance_sq, distance_sq)
        return not bool(np.any(min_distance_sq <= radius*radius+1e-12))

    def motion_is_free(self, start, end, grid):
        """Validate execution/shortcuts with this planner's configured disk."""
        return self.line_is_free(start, end, grid, margin=self.safety_margin,
                                 robot_radius=self.robot_radius)

    def traversable_mask(self, grid):
        """Inflate non-free cells by exact disk-to-cell-box clearance.

        The mask is recomputed from the supplied observation map, so newly
        occupied/unknown cells immediately invalidate old plans. No true
        environment map or stale inflation cache is used.
        """
        grid = np.asarray(grid)
        if grid.ndim != 2 or not grid.size:
            raise ValueError('grid must be a nonempty two-dimensional occupancy array')
        h, w = grid.shape
        blocked = grid != 0
        unsafe = blocked.copy()
        radius = self.clearance
        extent = int(np.ceil(radius+0.5))
        for dy in range(-extent, extent+1):
            for dx in range(-extent, extent+1):
                if (max(abs(dx)-0.5,0)**2 + max(abs(dy)-0.5,0)**2
                        > radius*radius+1e-12):
                    continue
                x0, x1 = max(0,-dx), min(w,w-dx)
                y0, y1 = max(0,-dy), min(h,h-dy)
                if x0 < x1 and y0 < y1:
                    unsafe[y0+dy:y1+dy, x0+dx:x1+dx] |= blocked[y0:y1, x0:x1]
        ys, xs = np.indices(grid.shape)
        unsafe |= ((xs-radius <= -0.5) | (xs+radius >= w-0.5) |
                   (ys-radius <= -0.5) | (ys+radius >= h-0.5))
        return ~unsafe

    @staticmethod
    def path_length(start, path):
        points = np.asarray([start, *path], float)
        return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())

    def smooth_path(self, start, path, grid):
        """Keep the farthest visible path node, removing unnecessary bends.

        The original A* search and its grid optimality are unchanged. The
        shortcut is no longer than its grid path and never crosses unknown
        space. Include the real, possibly fractional robot position so a
        replan does not silently teleport it to a grid-cell center.
        """
        if len(path) == 0:
            return []
        points = [np.asarray(start, float)]
        for point in path:
            point = np.asarray(point, float)
            if np.linalg.norm(point-points[-1]) > 1e-7:
                points.append(point)
        if not self.motion_is_free(points[0], points[0], grid):
            return []
        result, anchor = [tuple(points[0])], 0
        while anchor < len(points)-1:
            for end in range(len(points)-1, anchor, -1):
                if self.motion_is_free(points[anchor], points[end], grid):
                    result.append(tuple(points[end]))
                    anchor = end
                    break
            else:
                return []
        return result

    def path_is_free(self, start, path, grid):
        if not self.motion_is_free(start, start, grid):
            return False
        for end in path:
            if not self.motion_is_free(start, end, grid):
                return False
            start = end
        return True

    def shortcut_path(self, start, path, grid):
        """Use newly observed free space to skip a now-unnecessary corner."""
        points = list(path)
        for index in range(len(points)-1, 0, -1):
            if self.motion_is_free(start, points[index], grid):
                return points[index:]
        return points

    @staticmethod
    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    @staticmethod
    def cell(point):
        return tuple(np.rint(point).astype(int))

    def get_neighbors(self, node, grid):
        return self._neighbors(node, self.traversable_mask(grid))

    @staticmethod
    def _neighbors(node, safe):
        x, y = node
        h, w = safe.shape
        return [(nx, ny) for nx, ny in ((x+1,y),(x-1,y),(x,y+1),(x,y-1))
                if 0 <= nx < w and 0 <= ny < h and safe[ny,nx]]

    def search(self, start, goal, grid):
        actual_start, actual_goal = np.asarray(start, float), np.asarray(goal, float)
        if (not self.motion_is_free(actual_start, actual_start, grid) or
                not self.motion_is_free(actual_goal, actual_goal, grid)):
            return []
        start, goal = self.cell(actual_start), self.cell(actual_goal)
        safe = self.traversable_mask(grid)
        h, w = safe.shape
        for x, y in (start, goal):
            if not (0 <= x < w and 0 <= y < h) or not safe[y,x]:
                return []
        if (not self.motion_is_free(actual_start, start, grid) or
                not self.motion_is_free(goal, actual_goal, grid)):
            return []
        if start == goal and self.motion_is_free(actual_start, actual_goal, grid):
            return [tuple(actual_goal)]
        queue = [(self.heuristic(start, goal), 0, start)]
        cost, parent = {start: 0}, {}
        while queue:
            _, g, node = heapq.heappop(queue)
            if g != cost[node]:
                continue
            if node == goal:
                path = [node]
                while node != start:
                    node = parent[node]
                    path.append(node)
                path.reverse()
                if np.linalg.norm(actual_goal-np.asarray(goal)) > 1e-9:
                    path.append(tuple(actual_goal))
                return path
            # Adjacent cardinal cell centers in this exact inflated mask
            # have safe connecting segments. Manhattan remains admissible
            # and the returned grid route minimizes unit cardinal steps.
            for nxt in self._neighbors(node, safe):
                if g + 1 < cost.get(nxt, float('inf')):
                    cost[nxt], parent[nxt] = g + 1, node
                    heapq.heappush(queue, (g+1+self.heuristic(nxt,goal), g+1, nxt))
        return []

    def search_dynamic(self, start, goal, grid, dynamic_mask=None):
        """Plan on the latest map, temporarily blocking dynamic cells.

        A fresh call is intended after every sensor update.  The original
        ``search`` API remains unchanged for FrontierDetector compatibility.
        """
        if dynamic_mask is None:
            return self.search(start, goal, grid)
        blocked = np.asarray(dynamic_mask, dtype=bool)
        safe_grid = np.asarray(grid).copy()
        safe_grid[blocked] = 1
        return self.search(start, goal, safe_grid)
