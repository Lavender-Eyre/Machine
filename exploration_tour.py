"""Receding-horizon sensing tours built exclusively from the belief grid.

Complementary views cover different predicted observations. Their order is
optimized together on the known-free geodesic metric, with the known goal
as a terminal anchor. Only the first view is executed; scans revise the tour.
The sensor is used for geometry only, never its environment or raycast API.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra


def _free_graph(grid, visits=None, repeat_weight=0.):
    """Known-free graph; optional old-corridor costs affect decisions, not A*."""
    h, w = grid.shape
    index = np.arange(h*w).reshape(h,w)
    free = grid == 0
    rows, cols, costs = [], [], []
    visited = np.zeros(grid.shape, dtype=float)
    for (x,y), count in (visits or {}).items():
        if 0 <= x < w and 0 <= y < h:
            visited[y,x] = min(3.,max(0.,float(count)))
    for dx,dy in ((1,0),(0,1),(1,1),(-1,1)):
        ya,yb = slice(0,h-dy),slice(dy,h)
        xa,xb = (slice(0,w-dx),slice(dx,w)) if dx >= 0 else (slice(-dx,w),slice(0,w+dx))
        valid = free[ya,xa] & free[yb,xb]
        if dx and dy:
            valid &= free[ya,xb] & free[yb,xa]
        a,b = index[ya,xa][valid],index[yb,xb][valid]
        rows.extend((a,b)); cols.extend((b,a))
        cost = np.hypot(dx,dy)*(1.+repeat_weight*.5*(visited[ya,xa][valid]+visited[yb,xb][valid]))
        costs.extend((cost,cost))
    return csr_matrix((np.concatenate(costs),(np.concatenate(rows),np.concatenate(cols))),shape=(h*w,h*w))


def geodesic_matrix(points, grid, visits=None, repeat_weight=0.):
    """8-neighbor known-free distances without diagonal corner cutting.

    Optional repeat cost is a symmetric edge cost used only to choose/order
    sensing stops. The actual route is still computed by the unchanged A*.
    """
    h,w = grid.shape
    graph = _free_graph(grid,visits,repeat_weight)
    cells = np.rint(points).astype(int)
    ids = cells[:,1]*w+cells[:,0]
    return dijkstra(graph,directed=False,indices=ids)[:,ids]


def geodesic_cost_maps(robot_pos, grid, visits=None, repeat_weight=0.):
    """Physical and repeat-aware approach costs to all confirmed-free cells."""
    h,w = grid.shape
    x,y = np.rint(robot_pos).astype(int)
    unavailable = np.full(grid.shape,-1.,dtype=float)
    if not (0 <= x < w and 0 <= y < h and grid[y,x] == 0):
        return unavailable,unavailable.copy()
    physical = dijkstra(_free_graph(grid),directed=False,indices=y*w+x).reshape(grid.shape)
    if visits and repeat_weight > 0.:
        cost = dijkstra(_free_graph(grid,visits,repeat_weight),directed=False,
                        indices=y*w+x).reshape(grid.shape)
    else:
        cost = physical.copy()
    physical[~np.isfinite(physical)] = -1.
    cost[~np.isfinite(cost)] = -1.
    return physical,cost


def _route_length(route, distances):
    return float(sum(distances[a,b] for a,b in zip(route,route[1:])))


def _information_latency(route, distances, observation_bits):
    """Mean travel until each distinct predicted unknown cell is observed."""
    travelled = weighted_wait = 0.
    seen = int(observation_bits[0])
    count = 0
    for a,b in zip(route,route[1:]):
        travelled += distances[a,b]
        novel = int(observation_bits[b]) & ~seen
        gain = novel.bit_count()
        weighted_wait += travelled*gain
        count += gain
        seen |= int(observation_bits[b])
    return float(weighted_wait/max(1,count))


def order_views(distances, terminal=None, observation_bits=None, max_extra_distance=0.):
    """Cheapest insertion and 2-opt; start stays first, terminal stays last."""
    route = [0] if terminal is None else [0,terminal]
    todo = set(range(1,len(distances)))
    if terminal is not None:
        todo.remove(terminal)
    while todo:
        best = None
        for node in sorted(todo):
            for gap in range(1,len(route)+(terminal is None)):
                extra = distances[route[gap-1],node]
                if gap < len(route):
                    extra += distances[node,route[gap]]-distances[route[gap-1],route[gap]]
                proposal = float(extra),node,gap
                if best is None or proposal < best:
                    best = proposal
        _,node,gap = best
        route.insert(gap,node)
        todo.remove(node)
    for _ in range(12):
        changed = False
        for i in range(1,len(route)-1):
            for j in range(i+1,len(route)-(terminal is not None)):
                a,b,c = route[i-1],route[i],route[j]
                change = distances[a,c]-distances[a,b]
                if j+1 < len(route):
                    d = route[j+1]
                    change += distances[b,d]-distances[c,d]
                if change < -1e-8:
                    route[i:j+1] = reversed(route[i:j+1])
                    changed = True
        if not changed:
            break
    if observation_bits is None or len(route) <= 2:
        return route
    # Only the first stop is executed before the map changes. Equal-length
    # tours can have very different information prefixes, so minimize the
    # waiting distance for new cells within a strict full-tour detour budget.
    # This is not an unconstrained high-gain jump to the opposite map corner.
    limit = _route_length(route,distances)+max(0.,float(max_extra_distance))
    for _ in range(4):
        best = route
        best_key = (_information_latency(route,distances,observation_bits),
                    _route_length(route,distances),tuple(route))
        last = len(route)-(terminal is not None)
        for i in range(1,last):
            remainder = route[:i]+route[i+1:]
            for gap in range(1,last):
                proposal = remainder[:gap]+[route[i]]+remainder[gap:]
                length = _route_length(proposal,distances)
                if length > limit+1e-8:
                    continue
                key = (_information_latency(proposal,distances,observation_bits),
                       length,tuple(proposal))
                if key < best_key:
                    best,best_key = proposal,key
        if best == route:
            break
        route = best
    return route


def select_coverage_tour(detector, robot_pos, clusters, grid, sensor, astar,
                         exhaustive=False, allow_low_gain=False, goal=None):
    revision = hash(np.asarray(grid).tobytes())
    if revision != detector.revision:
        detector.failed.clear()
        detector.revision = revision
    detector._grid = grid
    detector._access_root = tuple(np.rint(robot_pos).astype(int))
    detector.best_path, detector.last_candidates, detector.planned_views = [], [], []
    detector.best_gain = detector.max_gain = detector.deferred_count = 0
    detector.ignored_view_count = 0
    detector.ignored_unknown_cells = set()
    detector.ignored_only = False
    detector.best_kind = None
    detector.selection_exhaustive = bool(exhaustive)
    detector.selection_diagnostics = {}

    def count(reason,amount=1):
        detector.selection_diagnostics[reason] = detector.selection_diagnostics.get(reason,0)+amount
        detector.decision_counts[reason] = detector.decision_counts.get(reason,0)+amount

    if not len(clusters):
        return None
    h,w = grid.shape
    repeat_weight = 0.1*max(0.,detector.path_revisit_weight)
    distance,approach_cost = geodesic_cost_maps(robot_pos,grid,detector.visited_cells,repeat_weight)
    band = max(1.,float(sensor.range))
    frontier_distance = detector._distances(np.concatenate(clusters),grid.shape,int(np.ceil(band)))
    safe = (grid == 0) & (distance >= 0) & (frontier_distance <= band)
    if not exhaustive:
        # Prefer clear observation positions; exhaustive recovery also checks
        # narrow known-free passages so clearance never hides a whole branch.
        obstacle = np.pad(grid != 0,1,constant_values=True)
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            safe &= ~obstacle[1+dy:1+dy+h,1+dx:1+dx+w]
    bins = {}
    for y,x in np.argwhere(safe):
        count('candidates_considered')
        p = (int(x),int(y))
        if np.linalg.norm(np.asarray(p)-robot_pos) <= 1e-5:
            count('current_position')
            continue
        if p in detector.failed:
            count('previously_failed')
            continue
        if detector._observed_views.get(p) == detector._local_signature(p,grid):
            count('unchanged_view')
            continue
        cells = detector.relevant_observations(p,grid,sensor)
        gain = len(cells)
        if not gain:
            count('zero_gain')
            continue
        # Compare average information per approach cost, not just nearest
        # grid cells. The sensor-sized denominator avoids one-cell hopping.
        travel = float(distance[y,x])
        utility = gain/(0.75*max(1.,sensor.range)+approach_cost[y,x])
        key = p if exhaustive else (x//2,y//2)
        entry = (utility,p,cells,travel)
        if key not in bins or utility > bins[key][0]:
            if key in bins:
                count('same_bin')
            bins[key] = entry
        else:
            count('same_bin')
    rows = sorted(bins.values(),key=lambda row:(-row[0],row[1]))
    detector.max_gain = max((len(row[2]) for row in rows),default=0)
    residual = {row[1]:detector.residual_observations(row[2],grid) for row in rows}
    if not allow_low_gain:
        ignored = [row for row in rows if residual[row[1]]]
        detector.ignored_view_count = len(ignored)
        count('tiny_residual',len(ignored))
        detector.ignored_unknown_cells = {int(cell) for row in ignored for cell in row[2]}
        # Filter BEFORE tour construction: a low-value point inserted in the
        # global tour would otherwise bypass the later small-detour check.
        rows = [row for row in rows if not residual[row[1]]]
        detector.ignored_only = bool(ignored and not rows)
    productive = [row for row in rows if not residual[row[1]]]
    local = [row for row in rows if residual[row[1]] and
             row[3] <= min(sensor.range,max(2.,detector.cleanup_steps_per_cell*len(row[2])))]
    detector.deferred_count = detector.ignored_view_count+len(rows)-len(productive)-len(local)
    if productive:
        # Finish the currently reachable neighborhood before crossing old
        # corridors into another branch. Radius uses path distance, so a view
        # across a wall cannot masquerade as a nearby room.
        regional_radius = max(1.5*sensor.range,1.25*min(row[3] for row in productive))
        regional = [row for row in productive if row[3] <= regional_radius]
        count('outside_current_region',len(productive)-len(regional))
        eligible,kind = regional+local,'productive'
    elif local:
        eligible,kind = local,'opportunistic'
    elif allow_low_gain:
        eligible,kind = rows,'recovery'
    else:
        return None
    if not eligible:
        return None
    # Weighted set cover: two views predicting the same observations do not
    # both get their full gain. Keep diverse views, not dense frontier cells.
    pool = []
    for utility,p,cells,travel in sorted(eligible,key=lambda row:(-row[0],row[1])):
        bits = 0
        for cell in cells:
            bits |= 1 << int(cell)
        pool.append((utility,p,bits,len(cells),travel))
    selected,covered = [],0
    for _ in range(16):
        best = None
        for index,(_,p,bits,gain,travel) in enumerate(pool):
            novel = (bits & ~covered).bit_count()
            if novel < max(1,0.15*gain):
                continue
            # Preserve the old-corridor charge after clustering and marginal
            # gain updates; otherwise this stage silently undoes revisit memory.
            score = novel/(0.75*max(1.,sensor.range)+approach_cost[p[1],p[0]])
            if best is None or score > best[0]:
                best = score,index
        if best is None:
            break
        _,index = best
        row = pool.pop(index)
        selected.append(row)
        covered |= row[2]
    count('redundant_prediction',sum((row[2] & ~covered).bit_count() < max(1,0.15*row[3])
                                    for row in pool))
    points = [np.rint(robot_pos),*[row[1] for row in selected]]
    terminal = None
    if goal is not None:
        gx,gy = np.rint(goal).astype(int)
        if 0 <= gx < w and 0 <= gy < h and distance[gy,gx] >= 0:
            terminal = len(points)
            points.append((gx,gy))
    distances = geodesic_matrix(points,grid,detector.visited_cells,repeat_weight)
    shortest_order = order_views(distances,terminal)
    bits = [0,*[row[2] for row in selected]]+([0] if terminal is not None else [])
    order = order_views(distances,terminal,observation_bits=bits,
                        max_extra_distance=min(2.,.05*_route_length(shortest_order,distances)))
    if len(order)>1 and order[1] != shortest_order[1]:
        count('first_leg_reordered')
    ordered = [i for i in order[1:] if i != terminal]
    detector.planned_views = [selected[i-1][1] for i in ordered]
    if productive and ordered and local:
        onward = selected[ordered[0]-1][1]
        remaining,_ = detector.path_distances(onward,grid)
        direct = distance[onward[1],onward[0]]
        # A patch the outgoing motion will scan does not need its own visit.
        path = astar.smooth_path(robot_pos,astar.search(robot_pos,onward,grid),grid)
        en_route = set()
        spent = 0.
        for a,b in zip(path,path[1:]):
            length = np.linalg.norm(np.asarray(b)-a)
            for offset in np.arange(1.,min(length,12.-spent)+.01,1.):
                p = np.asarray(a)+(np.asarray(b)-a)*offset/max(length,1e-9)
                en_route.update(detector.relevant_observations(p,grid,sensor))
            spent += length
            if spent >= 12.:
                break
        cheap = []
        for utility,p,cells,travel in local:
            extra = travel+remaining[p[1],p[0]]-direct
            if travel <= 6. and extra <= 2. and any(cell not in en_route for cell in cells):
                cheap.append((extra,travel,p,len(cells),utility))
        for extra,travel,p,gain,utility in sorted(cheap):
            path = astar.search(robot_pos,p,grid)
            if path and np.linalg.norm(np.asarray(p)-robot_pos) > 1e-5:
                detector.best_path,detector.best_gain,detector.best_kind = path,gain,'opportunistic'
                detector.last_candidates.append(dict(position=p,gain=gain,path_cost=travel,
                                                      score=utility,kind='opportunistic',extra_cost=extra))
                return np.asarray(p,dtype=float)
    for i in ordered:
        utility,p,bits,gain,travel = selected[i-1]
        path = astar.search(robot_pos,p,grid)
        if not path or np.linalg.norm(np.asarray(p)-robot_pos) <= 1e-5:
            detector.failed.add(p)
            count('astar_unreachable')
            continue
        detector.best_path,detector.best_gain,detector.best_kind = path,gain,kind
        detector.last_candidates.append(dict(position=p,gain=gain,path_cost=travel,
                                              score=utility,kind=kind,tour_views=len(ordered),
                                              approach_cost=float(approach_cost[p[1],p[0]]),
                                              repeat_cost=float(approach_cost[p[1],p[0]]-travel)))
        return np.asarray(p,dtype=float)
    return None
