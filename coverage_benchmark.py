"""Offline full-map, full-sensor-coverage route evaluation.

This module must run AFTER online navigation has stopped. Targets are all
free cells connected to the start in the raw map, observed with the actual
finite laser rays. They are not all cells that the robot must physically
visit. Coverage targets do not disappear when a larger robot cannot enter
a narrow passage: an infeasible cell-center observation model is reported
explicitly, without fabricating a complete-coverage reference.

A feasible any-angle reference is constructed using coverage-aware route
insertion, redundant-stop removal and 2-opt. A time/state-bounded exact A*
search also solves the explicit 8-neighbor, cell-center-scan model when it
can. A proof for that discrete model is NOT a proof for continuous motion.
Large-map reference values are labelled approximate, never global optima.
"""
from collections import deque
import heapq
import itertools
from time import perf_counter
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from astar import AStar


class CoverageBenchmark:
    def __init__(self, grid, start, goal, sensor_range, directions,
                 robot_radius=0.0, safety_margin=0.05):
        self.grid = np.asarray(grid).copy()
        self.start, self.goal = np.asarray(start, float), np.asarray(goal, float)
        self.sensor_range = float(sensor_range)
        self.directions = np.asarray(directions, float)
        norms = np.linalg.norm(self.directions, axis=1)
        self.directions = self.directions[norms > 0]/norms[norms > 0, None]
        self.offsets = self.directions[:,None,:]*np.arange(.5, self.sensor_range+.5, .5)[None,:,None]
        self.astar = AStar(robot_radius=robot_radius, safety_margin=safety_margin)
        self._trees = {}

    def _component(self):
        """Original coverage target set, independent of footprint inflation."""
        return self._connected_component(self.grid == 0)

    def _connected_component(self, allowed):
        h, w = self.grid.shape
        sx, sy = np.rint(self.start).astype(int)
        if not (0 <= sx < w and 0 <= sy < h and allowed[sy,sx]):
            return None
        free = np.zeros(self.grid.shape, dtype=bool)
        free[sy,sx] = True
        queue = deque([(sx,sy)])
        while queue:
            x,y = queue.popleft()
            for nx,ny in ((x-1,y),(x+1,y),(x,y-1),(x,y+1)):
                if 0 <= nx < w and 0 <= ny < h and allowed[ny,nx] and not free[ny,nx]:
                    free[ny,nx] = True
                    queue.append((nx,ny))
        return free

    def _prepare(self, free):
        """Separate all coverage targets from disk-safe observation poses."""
        pose_mask = self._connected_component(self.astar.traversable_mask(self.grid))
        if pose_mask is None:
            raise ValueError('Start has no safe disk-footprint observation pose')
        self.coverage_points = np.argwhere(free)[:,::-1]
        self.coverage_ids = np.full(self.grid.shape, -1, dtype=int)
        self.coverage_ids[free] = np.arange(len(self.coverage_points))
        self.points = np.argwhere(pose_mask)[:,::-1]
        self.n = len(self.points)
        self.ids = np.full(self.grid.shape, -1, dtype=int)
        self.ids[self.points[:,1],self.points[:,0]] = np.arange(self.n)
        sx,sy = np.rint(self.start).astype(int)
        gx,gy = np.rint(self.goal).astype(int)
        self.source, self.end = int(self.ids[sy,sx]), int(self.ids[gy,gx])
        self.full = (1 << len(self.coverage_points))-1
        self.visibility = [self.scan_bits(p) for p in self.points]
        self._trees.clear()
        h,w = self.grid.shape
        self.adj = [[] for _ in self.points]
        rows, cols, costs = [], [], []
        for node,(x,y) in enumerate(self.points):
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                nx,ny = x+dx,y+dy
                if not (0 <= nx < w and 0 <= ny < h) or self.ids[ny,nx] < 0:
                    continue
                if dx and dy and (self.ids[y,nx] < 0 or self.ids[ny,x] < 0):
                    continue  # no diagonal corner cutting
                if not self.astar.motion_is_free((x,y), (nx,ny), self.grid):
                    continue  # the entire disk sweep must remain safe
                other = int(self.ids[ny,nx])
                cost = float(np.hypot(dx,dy))
                self.adj[node].append((other,cost))
                rows.append(node); cols.append(other); costs.append(cost)
        self.graph = csr_matrix((costs,(rows,cols)), shape=(self.n,self.n))

    def scan_bits(self, point):
        """Same rounding, sample spacing, range and wall stopping as raycast."""
        h,w = self.grid.shape
        rays = np.rint(np.asarray(point)[None,None,:]+self.offsets).astype(int)
        x,y = rays[:,:,0], rays[:,:,1]
        inside = (x >= 0)&(x < w)&(y >= 0)&(y < h)
        x,y = np.clip(x,0,w-1),np.clip(y,0,h-1)
        visible = np.logical_and.accumulate(inside & (self.grid[y,x] == 0),axis=1)
        observed = self.coverage_ids[y[visible],x[visible]]
        px,py = np.rint(point).astype(int)
        if 0 <= px < w and 0 <= py < h:
            observed = np.append(observed,self.coverage_ids[py,px])
        bits = 0
        for node in np.unique(observed):
            if node >= 0:
                bits |= 1 << int(node)
        return bits

    def tree(self, node):
        if node not in self._trees:
            self._trees[node] = dijkstra(self.graph, directed=False, indices=node, return_predecessors=True)
        return self._trees[node]

    def node_path(self, a, b):
        _, parents = self.tree(a)
        path = [b]
        while path[-1] != a:
            previous = int(parents[path[-1]])
            if previous < 0:
                raise RuntimeError('Disconnected offline route')
            path.append(previous)
        return path[::-1]

    def route_bits(self, route):
        bits = 0
        for node in route:
            bits |= self.visibility[node]
        return bits

    def greedy_cover(self):
        """Select sensing stops by extra route length per newly seen cell."""
        route = [self.source,self.end]
        covered = self.route_bits(route)
        while covered != self.full:
            missing = self.full ^ covered
            gains = np.array([(mask & missing).bit_count() for mask in self.visibility])
            added = np.full(self.n,np.inf)
            gaps = np.zeros(self.n,dtype=int)
            for gap,(a,b) in enumerate(zip(route,route[1:])):
                da,db = self.tree(a)[0],self.tree(b)[0]
                cost = np.maximum(0.,da+db-da[b])
                improve = cost < added
                added[improve],gaps[improve] = cost[improve],gap
            score = gains/(1.+added)
            node = int(np.argmax(score))
            if gains[node] == 0:
                raise RuntimeError('No observation pose for an uncovered reachable cell')
            route.insert(int(gaps[node])+1,node)
            covered |= self.visibility[node]
        # Remove redundant sensing stops, preserving full sensor coverage.
        for i in range(len(route)-2,0,-1):
            if self.route_bits(route[:i]+route[i+1:]) == self.full:
                route.pop(i)
        # Fixed endpoints; a route segment may be reversed only internally.
        for _ in range(20):
            changed = False
            for i in range(1,len(route)-2):
                for j in range(i+1,len(route)-1):
                    a,b,c,d = route[i-1],route[i],route[j],route[j+1]
                    da,db,dc = self.tree(a)[0],self.tree(b)[0],self.tree(c)[0]
                    if da[c]+db[d] < da[b]+dc[d]-1e-8:
                        route[i:j+1] = reversed(route[i:j+1])
                        changed = True
            if not changed:
                break
        return route

    def expand(self, stops):
        path = [stops[0]]
        for a,b in zip(stops,stops[1:]):
            path.extend(self.node_path(a,b)[1:])
        return path

    def continuous_route(self, stops):
        """Preserve sensing stops while shortening travel between them."""
        route = [tuple(self.points[stops[0]].astype(float))]
        for a,b in zip(stops,stops[1:]):
            raw = self.points[self.node_path(a,b)]
            shortened = self.astar.smooth_path(route[-1],raw,self.grid)
            if not shortened:
                raise RuntimeError('Unsafe full-map shortcut')
            route.extend(shortened[1:])
        return route

    def exact_grid_search(self, incumbent, seconds, state_limit=50000):
        """Bounded A* over (cell, observed mask), exact for the stated model.

        The feasible incumbent covers the whole component and ends at goal.
        Shortest distance to goal is an admissible lower bound; the minimum
        open f value certifies a bound even if time or state limits stop us.
        """
        upper = sum(float(np.linalg.norm(self.points[b]-self.points[a]))
                    for a,b in zip(incumbent,incumbent[1:]))
        to_goal = self.tree(self.end)[0]
        initial = (self.source,self.visibility[self.source])
        costs,parents = {initial:0.},{}
        counter = itertools.count()
        queue = [(float(to_goal[self.source]),next(counter),0.,initial)]
        lower = float(to_goal[self.source])
        deadline = perf_counter()+max(0.,seconds)
        while queue:
            lower = queue[0][0]
            if lower >= upper-1e-8:
                return incumbent,upper,upper,True,'optimal_grid_model'
            if perf_counter() >= deadline or len(costs) >= state_limit:
                return incumbent,upper,lower,False,'search_limit'
            _,_,cost,state = heapq.heappop(queue)
            if cost > costs.get(state,np.inf)+1e-9:
                continue
            node,bits = state
            if node == self.end and bits == self.full:
                path = [node]
                while state != initial:
                    state = parents[state]
                    path.append(state[0])
                path.reverse()
                return path,cost,cost,True,'optimal_grid_model'
            for other,edge in self.adj[node]:
                nxt = (other,bits | self.visibility[other])
                value = cost+edge
                if value+to_goal[other] >= upper-1e-8 or value >= costs.get(nxt,np.inf)-1e-9:
                    continue
                costs[nxt],parents[nxt] = value,state
                heapq.heappush(queue,(value+to_goal[other],next(counter),value,nxt))
        return incumbent,upper,upper,True,'optimal_grid_model'

    def calculate(self, actual_length, observed_grid, reached_goal, exact_seconds=3.0):
        began = perf_counter()
        result = dict(status='unavailable', actual_path_length=float(actual_length),
                      optimal_path_length=None, reference_path_length=None,
                      actual_to_optimal_ratio=None, actual_to_reference_ratio=None,
                      actual_to_optimal_ratio_bounds=None,
                      reference_coverage=None, actual_coverage=None, comparable=False,
                      coverage_definition='radar_observes_all_start_reachable_free_cells',
                      coverage_target_model='raw_map_4_connected_free_component_no_footprint_shrink',
                      robot_radius=self.astar.robot_radius,
                      safety_margin=self.astar.safety_margin,
                      effective_clearance=self.astar.clearance,
                      reference_motion_model='circular_disk_exact_swept_clearance',
                      grid_model='8_neighbor_disk_motion_scans_at_cell_centers_only')
        free = self._component()
        if free is None:
            result['status'] = 'invalid_start'
            return result
        target_count = int(free.sum())
        result['required_free_cells'] = target_count
        result['actual_coverage'] = float(np.count_nonzero(free & (np.asarray(observed_grid) == 0))/target_count)
        h,w = self.grid.shape
        gx,gy = np.rint(self.goal).astype(int)
        if not (0 <= gx < w and 0 <= gy < h) or not free[gy,gx]:
            result['status'] = 'goal_unreachable'
            return result
        if not (np.allclose(self.start,np.rint(self.start)) and np.allclose(self.goal,np.rint(self.goal))):
            result['status'] = 'non_grid_endpoint_unsupported'
            return result
        if not self.astar.motion_is_free(self.start, self.start, self.grid):
            result['status'] = 'invalid_start_for_footprint'
            return result
        self._prepare(free)
        result['navigable_observation_poses'] = self.n
        if self.end < 0 or not self.astar.motion_is_free(self.goal, self.goal, self.grid):
            result['status'] = 'goal_unreachable_in_footprint_grid_model'
            return result
        observable = self.route_bits(range(self.n))
        result['observable_required_cells'] = observable.bit_count()
        result['grid_model_observable_coverage'] = observable.bit_count()/target_count
        if observable != self.full:
            # Continuous scan locations might see more than cell centers.
            # This is a limitation of the benchmark model, not a proof that
            # the physical task is impossible. Keep the original target set.
            result['status'] = 'coverage_unobservable_in_footprint_grid_model'
            return result
        stops = self.greedy_cover()
        incumbent = self.expand(stops)
        discrete,upper,lower,proven,search_status = self.exact_grid_search(incumbent,exact_seconds)
        continuous = self.continuous_route(stops)
        length = self.astar.path_length(continuous[0],continuous[1:])
        if upper < length-1e-8:
            # Keep every scanned vertex of an exact-search improvement.
            # Blindly smoothing across those vertices could lose coverage.
            continuous = [tuple(self.points[node].astype(float)) for node in discrete]
            length = upper
            stops = discrete
        if self.route_bits(stops) != self.full or not self.astar.path_is_free(continuous[0],continuous[1:],self.grid):
            raise RuntimeError('Offline reference failed full-coverage/safety verification')
        # Valid even for continuous poses: rounding can observe a cell whose
        # center is up to sqrt(2)/2 beyond the ray's continuous endpoint.
        radius = self.sensor_range+np.sqrt(2)/2
        ds = np.linalg.norm(self.coverage_points-self.start,axis=1)
        dg = np.linalg.norm(self.coverage_points-self.goal,axis=1)
        continuous_lower = max(float(np.linalg.norm(self.goal-self.start)),
                               float(np.max(np.maximum(0.,ds-radius)+np.maximum(0.,dg-radius))))
        global_proven = abs(length-continuous_lower) <= 1e-7
        complete = bool(reached_goal and result['actual_coverage'] == 1.)
        result.update(status='optimal_proven' if global_proven else 'approximate_reference',
                      reference_path_length=float(length), reference_coverage=1.,
                      optimal_path_length=float(length) if global_proven else None,
                      actual_to_reference_ratio=float(actual_length/length) if length > 1e-9 else None,
                      actual_to_optimal_ratio=float(actual_length/length) if global_proven and complete and length > 1e-9 else None,
                      comparable=complete, continuous_lower_bound=continuous_lower,
                      actual_to_optimal_ratio_bounds=[float(actual_length/length),
                                                     float(actual_length/continuous_lower)]
                      if complete and length > 1e-9 and continuous_lower > 1e-9 else None,
                      grid_model_optimum=float(upper) if proven else None,
                      grid_model_upper_bound=float(upper), grid_model_lower_bound=float(lower),
                      grid_model_gap=float(max(0.,upper-lower)/upper) if upper > 1e-9 else 0.,
                      grid_search_status=search_status, grid_search_time_limit=float(exact_seconds),
                      reference_route=[list(p) for p in continuous], observation_stops=len(stops),
                      seconds=perf_counter()-began)
        return result


def print_benchmark(result):
    """Print units, feasibility, optimality and coverage comparability."""
    print(f'Actual path length: {result["actual_path_length"]:.3f} grid units')
    if 'robot_radius' in result:
        print(f'Reference robot radius: {result["robot_radius"]:.3f}; '
              f'safety margin: {result["safety_margin"]:.3f} grid units')
    if result['actual_coverage'] is not None:
        print(f'Actual reachable-free coverage: {100*result["actual_coverage"]:.4f}%')
    if result['reference_path_length'] is None:
        print(f'Optimal full-coverage path length: N/A ({result["status"]})')
        print('Actual / optimal path length: N/A')
        return
    optimum = result['optimal_path_length']
    if optimum is not None:
        print(f'Optimal full-coverage path length: {optimum:.3f} grid units (proven)')
    else:
        print('Optimal full-coverage path length: N/A (global optimum not proven)')
    print(f'Full-coverage reference length: {result["reference_path_length"]:.3f} grid units '
          f'({result["status"]}; reference coverage=100%)')
    ratio = result['actual_to_reference_ratio']
    if ratio is None:
        print('Actual / reference path length: N/A (zero-length reference)')
    else:
        qualification = 'same coverage task' if result['comparable'] else 'INCOMPLETE actual task; not an efficiency score'
        print(f'Actual / reference path length: {ratio:.6f} ({qualification})')
    ratio_opt = result['actual_to_optimal_ratio']
    print('Actual / proven optimal path length: '+('N/A' if ratio_opt is None else f'{ratio_opt:.6f}'))
    print(f'Continuous full-coverage optimum bounds: [{result["continuous_lower_bound"]:.3f}, '
          f'{result["reference_path_length"]:.3f}] grid units')
    ratio_bounds = result['actual_to_optimal_ratio_bounds']
    if ratio_bounds is not None:
        print(f'Actual / true optimum ratio bounds: [{ratio_bounds[0]:.6f}, {ratio_bounds[1]:.6f}]')
    print(f'Grid-model coverage optimum bounds: [{result["grid_model_lower_bound"]:.3f}, '
          f'{result["grid_model_upper_bound"]:.3f}]; gap={100*result["grid_model_gap"]:.2f}%; '
          f'{result["grid_search_status"]} (discrete model, not continuous-motion optimum)')
    print(f'Offline coverage calculation: {result["seconds"]:.2f} s')
