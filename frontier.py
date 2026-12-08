"""Safe observation poses generated from frontier clusters, not their centroids."""
from collections import deque
import numpy as np


class FrontierDetector:
    def __init__(self, min_cluster_size=1, standoff=1.0, clearance=1.0,
                 info_weight=1.0, travel_weight=0.8, risk_weight=8.0,
                 revisit_weight=15.0, revisit_radius=3.0,
                 path_revisit_weight=1.5, productive_gain=8,
                 cleanup_steps_per_cell=2.0, policy='tour', residual_cell_limit=6,
                 policy_weights=(1., .35, .2, .25),
                 normalization_scales=(64., 40., 1., 1.), history_window=200):
        if policy not in ('tour', 'legacy', 'nearest', 'gain', 'balanced'):
            raise ValueError('policy must be tour, legacy, nearest, gain or balanced')
        self.policy = policy
        from comparison_policy import PolicyConfig
        self.policy_config = PolicyConfig(tuple(policy_weights), tuple(normalization_scales))
        self.history_window = max(1, int(history_window))
        # The reference policies use a finite trajectory window. Keep the
        # existing cumulative map for tour so its behavior stays unchanged.
        self._recent_motion = deque()
        self.recent_cells = {}
        self.last_policy_candidates = []
        self.planned_views = []
        self.selection_diagnostics = {}
        self.decision_counts = {}
        self._access_root = None
        self._access_signature = None
        self._possible_access = None
        self.residual_cell_limit = max(0, int(residual_cell_limit))
        self._region_signature = None
        self._unknown_labels = self._unknown_sizes = None
        self._free_labels = None
        self._region_neighbors = {}
        self._expanding_free_regions = set()
        self.ignored_view_count = 0
        self.ignored_unknown_cells = set()
        self.ignored_only = False
        self.min_cluster_size = min_cluster_size
        self.standoff, self.clearance = standoff, clearance
        self.weights = info_weight, travel_weight, risk_weight, revisit_weight
        self.revisit_radius = revisit_radius
        self.path_revisit_weight = path_revisit_weight
        self.visited_frontiers = deque(maxlen=256)
        # A compact trajectory heat map.  It penalizes repeatedly traversing
        # the same corridor while still allowing a necessary return route.
        self.visited_cells = {}
        self.failed = set()
        self.revision = None
        self.best_gain = 0
        self.last_candidates = []
        self.dynamic_cells = set()
        self.best_path = []
        self._grid = None
        self._observed_views = {}
        self._ray_cache = {}
        self._gain_cache = {}
        self.max_gain = 0
        self.selection_exhaustive = False
        self.productive_gain = max(1, int(productive_gain))
        self.cleanup_steps_per_cell = max(0., float(cleanup_steps_per_cell))
        self.deferred_count = 0
        self.best_kind = None

    def route_worthwhile(self, gain, remaining_steps):
        """Abandon a long approach after scans reduce its remaining value.

        Recovery targets are explicitly allowed to finish: they may be needed
        to meet the coverage floor or to resolve an unknown terminal goal.
        """
        return (self.best_kind == 'recovery' or gain >= self.productive_gain or
                remaining_steps <= max(2., self.cleanup_steps_per_cell*gain))

    def detect(self, grid):
        """Return list of (N,2) integer arrays; coordinates are (x,y)."""
        grid = np.asarray(grid)
        if grid.ndim != 2:
            raise ValueError('grid must be two-dimensional')
        h, w = grid.shape
        unknown = np.pad(grid == -1, 1)
        adjacent = np.zeros_like(grid, dtype=bool)
        for dy in (-1,0,1):
            for dx in (-1,0,1):
                if dx or dy:
                    adjacent |= unknown[1+dy:1+dy+h,1+dx:1+dx+w]
        cells = set(map(tuple, np.argwhere((grid == 0) & adjacent)[:, ::-1]))
        clusters = []
        while cells:
            seed = min(cells)
            cells.remove(seed)
            queue, group = deque([seed]), []
            while queue:
                x,y = queue.popleft()
                group.append((x,y))
                for dx in (-1,0,1):
                    for dy in (-1,0,1):
                        p = (x+dx,y+dy)
                        if p in cells:
                            cells.remove(p)
                            queue.append(p)
            if len(group) >= self.min_cluster_size:
                clusters.append(np.asarray(group, dtype=int))
        return clusters

    @staticmethod
    def _distances(seeds, shape, limit=None):
        """Eight-neighbor distance used for frontier stand-off candidates."""
        result = np.full(shape, np.inf)
        layer = np.zeros(shape, dtype=bool)
        for x,y in seeds:
            result[y,x] = 0
            layer[y,x] = True
        h,w = shape
        for step in range(1, int(limit if limit is not None else max(shape))+1):
            padded = np.pad(layer, 1)
            adjacent = np.zeros(shape, dtype=bool)
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    adjacent |= padded[1+dy:1+dy+h, 1+dx:1+dx+w]
            layer = adjacent & np.isinf(result)
            if not layer.any():
                break
            result[layer] = step
        return result

    @staticmethod
    def path_distances(robot_pos, grid, visits=None):
        """One uniform-cost search for exact distance to ALL known free cells.

        Same four-neighbor movement/cost as A*. Repeated-path cost only breaks
        ties between equally short routes; it never sacrifices path length.
        """
        h, w = grid.shape
        sx, sy = np.rint(robot_pos).astype(int)
        distance = np.full(grid.shape, -1, dtype=int)
        repeat = np.zeros(grid.shape, dtype=float)
        if not (0 <= sx < w and 0 <= sy < h and grid[sy, sx] == 0):
            return distance, repeat
        visits = visits or {}
        distance[sy, sx] = 0
        queue = deque([(int(sx), int(sy))])
        while queue:
            x, y = queue.popleft()
            for nx, ny in ((x+1,y), (x-1,y), (x,y+1), (x,y-1)):
                if not (0 <= nx < w and 0 <= ny < h and grid[ny,nx] == 0):
                    continue
                cost = repeat[y,x]+min(3, visits.get((nx,ny), 0))
                if distance[ny,nx] < 0:
                    distance[ny,nx] = distance[y,x]+1
                    repeat[ny,nx] = cost
                    queue.append((nx,ny))
                elif distance[ny,nx] == distance[y,x]+1:
                    repeat[ny,nx] = min(repeat[ny,nx], cost)
        return distance, repeat

    def information_gain(self, point, grid, sensor):
        return len(self.relevant_observations(point, grid, sensor))

    def residual_observations(self, cells, grid):
        """Few visible cells count as residue only if their regions are tiny.

        A narrow doorway may expose just one unknown cell leading to a large
        unobserved region. It must remain eligible despite its low ray gain.
        Region labels are optimistic belief-map connectivity, not motion paths.
        """
        if not len(cells) or len(cells) >= self.productive_gain or self.residual_cell_limit == 0:
            return False
        signature = grid.tobytes()
        if signature != self._region_signature:
            from scipy.ndimage import label
            labels,_ = label(grid == -1)
            self._unknown_labels = labels.ravel()
            self._unknown_sizes = np.bincount(self._unknown_labels)
            free_labels,_ = label(grid == 0)
            self._free_labels = free_labels
            neighbors = {}
            for unknown,free in ((labels[1:,:],free_labels[:-1,:]),
                                 (labels[:-1,:],free_labels[1:,:]),
                                 (labels[:,1:],free_labels[:,:-1]),
                                 (labels[:,:-1],free_labels[:,1:])):
                adjacent = (unknown > 0) & (free > 0)
                pairs = np.unique(np.column_stack((unknown[adjacent],free[adjacent])),axis=0)
                for region,component in pairs:
                    neighbors.setdefault(int(region),set()).add(int(component))
            self._region_neighbors = neighbors
            self._expanding_free_regions = {component for region,components in neighbors.items()
                                           if self._unknown_sizes[region] > self.residual_cell_limit
                                           for component in components}
            self._region_signature = signature
        regions = self._unknown_labels[cells]
        if np.max(self._unknown_sizes[regions]) > self.residual_cell_limit:
            return False
        root_component = 0
        if self._access_root is not None:
            x,y = self._access_root
            root_component = self._free_labels[y,x]
        for region in np.unique(regions):
            neighbors = self._region_neighbors.get(int(region),set())
            # A tiny unknown bridge can connect a currently disconnected
            # observed free island to a large frontier beyond sensor range.
            # Keep that access route; a tiny dead-end island alone is optional.
            if len(neighbors) > 1 and any(component != root_component and
                                         component in self._expanding_free_regions
                                         for component in neighbors):
                return False
        return True

    def is_residual_target(self, point, grid, sensor):
        return self.residual_observations(self.relevant_observations(point, grid, sensor), grid)

    def relevant_observations(self, point, grid, sensor):
        cells = self.predicted_observations(point, grid, sensor)
        if self.policy == 'legacy' or self._access_root is None:
            return cells
        signature = grid.tobytes()
        if signature != self._access_signature:
            from scipy.ndimage import label
            labels,_ = label(grid != 1)  # optimistic connectivity, not a motion map
            x,y = self._access_root
            self._possible_access = (labels == labels[y,x]).ravel() & (labels.ravel() != 0)
            self._access_signature = signature
        # An unknown pocket enclosed by OBSERVED walls cannot contain free
        # space reachable from the start. Chasing it does not serve the
        # reachable-free coverage task. No hidden cell is classified as wall.
        return cells[self._possible_access[cells]]

    def predicted_observations(self, point, grid, sensor):
        """Optimistic ray estimate using ONLY belief grid and sensor geometry.

        Rays stop at known obstacles. Unknown cells may contain unobserved walls,
        so this estimate is not a promise of actual observed gain.
        """
        key = (float(sensor.range), np.asarray(sensor.directions).tobytes())
        x0, y0 = np.rint(point).astype(int)
        radius = int(np.ceil(sensor.range))+1
        signature = (grid.shape, grid[max(0,y0-radius):y0+radius+1,
                                      max(0,x0-radius):x0+radius+1].tobytes())
        cache_key = (tuple(np.asarray(point, float)), key)
        previous = self._gain_cache.get(cache_key)
        if previous is not None and previous[0] == signature:
            return previous[1]
        if key not in self._ray_cache:
            distances = np.arange(0.5, float(sensor.range)+0.01, 0.5)
            directions = np.asarray(sensor.directions, dtype=float)
            directions = directions/np.linalg.norm(directions, axis=1)[:,None]
            self._ray_cache[key] = directions[:,None,:]*distances[None,:,None]
        rays = np.rint(np.asarray(point)[None,None,:]+self._ray_cache[key]).astype(int)
        h,w = grid.shape
        x,y = rays[:,:,0], rays[:,:,1]
        inside = (x>=0)&(x<w)&(y>=0)&(y<h)
        values = grid[np.clip(y,0,h-1),np.clip(x,0,w-1)]
        visible = np.logical_and.accumulate(inside & (values != 1), axis=1)
        if self.policy == 'tour':
            # Unknown cells may be walls. Credit the first unknown layer,
            # not an entire hypothetical room behind an unobserved wall.
            # Later scans expose deeper layers automatically. Six half-cell
            # samples represent roughly three unseen cells along a ray.
            depth = np.cumsum(visible & (values == -1),axis=1)
            visible &= depth <= 6
        indices = y*w+x
        cells = np.unique(indices[visible & (values == -1)])
        self._gain_cache[cache_key] = (signature, cells)
        return cells

    @staticmethod
    def structural_gain(point, frontier_clusters, radius=10.0):
        """Reward viewpoints that open several frontier directions.

        This is a belief-map proxy for discovering a room junction or a new
        topological branch: nearby, distinct frontier clusters contribute,
        while a lone wall-end frontier contributes little.
        """
        p = np.asarray(point, float)
        value = 0.0
        for cluster in frontier_clusters:
            center = np.mean(cluster, axis=0)
            d = float(np.linalg.norm(center - p))
            if d <= radius:
                value += 1.0 + min(1.0, len(cluster) / 20.0)
        return value

    def mark_reached(self, point):
        self.visited_frontiers.append(np.asarray(point, float).copy())
        if self._grid is not None:
            p = tuple(np.rint(point).astype(int))
            self._observed_views[p] = self._local_signature(p, self._grid)

    @staticmethod
    def _local_signature(point, grid):
        x, y = point
        return grid[max(0,y-12):y+13, max(0,x-12):x+13].tobytes()

    def record_motion(self, point):
        cell = tuple(np.rint(point).astype(int))
        self.visited_cells[cell] = self.visited_cells.get(cell, 0) + 1
        self._recent_motion.append(cell)
        self.recent_cells[cell] = self.recent_cells.get(cell, 0) + 1
        while len(self._recent_motion) > self.history_window:
            expired = self._recent_motion.popleft()
            self.recent_cells[expired] -= 1
            if self.recent_cells[expired] == 0:
                del self.recent_cells[expired]

    def mark_failed(self, point):
        self.failed.add(tuple(np.rint(point).astype(int)))

    def clear_failed(self):
        """Forget temporary failures when switching to final goal navigation."""
        self.failed.clear()

    def set_dynamic_changes(self, cells):
        """Provide recent sensor/map changes for dynamic-area prioritization."""
        self.dynamic_cells = {tuple(np.asarray(c, dtype=int)) for c in cells}

    def select_viewpoint(self, robot_pos, frontier_clusters, grid, sensor, astar,
                         exhaustive=False, allow_low_gain=False, goal=None):
        if self.policy in ('nearest', 'gain', 'balanced'):
            from comparison_policy import select_comparison_viewpoint
            return select_comparison_viewpoint(self, robot_pos, frontier_clusters,
                                               grid, sensor, astar, exhaustive,
                                               allow_low_gain)
        if self.policy == 'tour':
            from exploration_tour import select_coverage_tour
            return select_coverage_tour(self, robot_pos, frontier_clusters, grid,
                                        sensor, astar, exhaustive, allow_low_gain, goal)
        # Failures are valid only until the map changes; visits are soft penalties.
        revision = hash(np.asarray(grid).tobytes())
        if revision != self.revision:
            self.failed.clear()
            self.revision = revision
        self.best_gain, self.last_candidates = 0, []
        self.max_gain = 0
        self.deferred_count = 0
        self.best_kind = None
        self.selection_exhaustive = bool(exhaustive)
        self.best_path = []
        self._grid = grid
        if len(frontier_clusters) == 0:
            return None
        boundary = np.concatenate(frontier_clusters)
        band = max(self.standoff, float(sensor.range)*(1.0 if exhaustive else 0.6))
        distance = self._distances(boundary, grid.shape, int(np.ceil(band)))
        route_distance, route_repeat = self.path_distances(robot_pos, grid, self.visited_cells)
        h,w = grid.shape
        safe = grid == 0
        # Require clearance from observed obstacles and from map exterior.
        # Cleanup inspects ALL reachable free observation poses, including
        # narrow doorways excluded by preferred clearance and stand-off. The
        # environment's Robot is a point agent; a 0.5-cell clearance still
        # stays inside a known-free cell. It never allows unknown-cell motion.
        clearance = min(self.clearance, 0.5) if exhaustive else self.clearance
        radius = int(np.ceil(clearance))
        occupied = np.pad(grid == 1, radius, constant_values=True)
        for dy in range(-radius,radius+1):
            for dx in range(-radius,radius+1):
                if dx*dx+dy*dy <= clearance**2:
                    safe &= ~occupied[radius+dy:radius+dy+h,radius+dx:radius+dx+w]
        candidates = np.argwhere(safe & (distance >= (0 if exhaustive else self.standoff)) &
                                 (distance <= band) & (route_distance > 0))[:,::-1]
        # One representative per 2x2 area bounds ray evaluation cost.
        bins = {}
        for x,y in candidates:
            key = (x,y) if exhaustive else (x//2,y//2)
            bins.setdefault(key,(x,y))
        alpha,beta,gamma,delta = self.weights
        cluster_centers = np.asarray([c.mean(axis=0) for c in frontier_clusters])
        cluster_values = np.asarray([1.+min(1.,len(c)/20.) for c in frontier_clusters])
        old_views = np.asarray(self.visited_frontiers)
        ranked = []
        for p in bins.values():
            travel = float(np.linalg.norm(np.asarray(p)-robot_pos))
            if travel <= 0.5 or p in self.failed:
                continue
            if self._observed_views.get(p) == self._local_signature(p, grid):
                continue
            gain = self.information_gain(p,grid,sensor)
            if gain == 0:
                continue
            x,y = p
            risk = float(np.mean(grid[max(0,y-3):y+4,max(0,x-3):x+4] == 1))
            revisit = (float(np.max(np.exp(-np.sum((old_views-p)**2, axis=1)/
                                         (2*self.revisit_radius**2)))) if len(old_views) else 0.)
            structure = float(cluster_values[np.linalg.norm(cluster_centers-p, axis=1) <= 10].sum())
            dynamic_gain = sum(np.exp(-np.linalg.norm(np.asarray(p)-np.asarray(c)) /
                                      5.0) for c in self.dynamic_cells)
            ranked.append((alpha*gain-gamma*risk-delta*revisit,p,gain,
                           structure,dynamic_gain))
        # Keep the raw global maximum for the exploration-completion audit.
        # A deferred low-yield view is not an unreachable or exhausted view.
        self.max_gain = max((row[2] for row in ranked), default=0)
        routed = []
        for base_score,p,gain,structure,dynamic_gain in ranked:
            x, y = p
            path_cost = int(route_distance[y,x])
            corridor_revisit = route_repeat[y,x]
            # Prefer short *feasible* routes.  A logarithm keeps information
            # gain useful without allowing a distant high-gain frontier to
            # dominate and create a long out-and-back tour.
            quality_penalty = base_score - alpha * gain
            score = (-beta * path_cost
                     + alpha * np.log1p(gain)
                     + 0.5 * np.log1p(structure)
                     + 0.35 * np.log1p(dynamic_gain)
                     + quality_penalty
                     # Charge for total repeated travel, not its average.
                     # A long retrace used to cost the same as a short one.
                     - 0.1*self.path_revisit_weight * corridor_revisit)
            routed.append((score,p,gain,path_cost))

        productive = [row for row in routed if row[2] >= self.productive_gain]
        productive.sort(key=lambda row: (-row[0], row[1]))
        # Sweep small patches while already passing their branch. The exact
        # extra distance via a view must fit its information budget. Euclidean
        # proximity cannot detect a wall or a long corridor detour.
        onward = None
        if productive:
            onward = productive[0][1]
        elif goal is not None:
            gx, gy = np.rint(goal).astype(int)
            if 0 <= gx < w and 0 <= gy < h and route_distance[gy,gx] >= 0:
                onward = (gx, gy)
        low_local = [row for row in routed if row[2] < self.productive_gain and
                     row[3] <= min(float(sensor.range), max(2., self.cleanup_steps_per_cell*row[2]))]
        onward_distance = None
        if onward is not None and low_local:
            onward_distance, _ = self.path_distances(onward, grid)
            direct_cost = route_distance[onward[1], onward[0]]

        opportunistic = []
        for row in low_local:
            _, (x,y), gain, travel = row
            budget = max(2., self.cleanup_steps_per_cell*gain)
            extra = travel
            if onward_distance is not None:
                extra = travel + onward_distance[y,x] - direct_cost
            # Keep low-yield targets local, even when they are on a distant
            # goal route. The sensor will observe them en route later.
            if travel <= min(float(sensor.range), budget) and extra <= min(4., budget):
                opportunistic.append(row)

        self.deferred_count = len(routed)-len(productive)-len(opportunistic)
        if opportunistic:
            # Clear a nearby patch before leaving the branch, then re-evaluate
            # using the new scan. No fixed itinerary or manual waypoint.
            eligible = opportunistic
            kind = 'opportunistic'
        elif productive:
            eligible, kind = productive, 'productive'
        elif allow_low_gain:
            eligible, kind = routed, 'recovery'
        else:
            eligible, kind = [], None
        for score,p,gain,path_cost in sorted(eligible, key=lambda row: (-row[0],row[1])):
            path = astar.search(robot_pos,p,grid)
            if len(path) < 2:
                self.failed.add(p)
                continue
            self.best_path = path
            self.best_gain = gain
            self.best_kind = kind
            self.last_candidates.append(dict(position=p, gain=gain, score=score,
                                             path_cost=path_cost, kind=kind))
            return np.asarray(p,dtype=float)
        return None
