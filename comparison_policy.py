"""Controlled S1/S2/S3 policies from the research proposal.

All three policies receive the same geometric candidates, sensor prediction,
residual filtering, and safe A* routes. Only their final ranking differs.
Defaults are explicit fixed settings, not claimed validation-tuned weights.
No function has access to a simulator or its true map.
"""
from dataclasses import dataclass
import numpy as np
from scipy.ndimage import distance_transform_edt


@dataclass(frozen=True)
class PolicyConfig:
    weights: tuple = (1., .35, .2, .25)
    scales: tuple = (64., 40., 1., 1.)

    def __post_init__(self):
        weights, scales = np.asarray(self.weights), np.asarray(self.scales)
        if (weights.shape != (4,) or scales.shape != (4,) or
                not np.all(np.isfinite(weights)) or not np.all(np.isfinite(scales)) or
                np.any(weights < 0) or np.any(scales <= 0)):
            raise ValueError('four finite nonnegative weights and positive scales are required')

    def normalized(self, gain, distance, risk, revisit):
        return tuple(float(value/scale) for value, scale in
                     zip((gain, distance, risk, revisit), self.scales))

    def score(self, gain, distance, risk, revisit):
        values = self.normalized(gain, distance, risk, revisit)
        return float(sum(sign*weight*value for sign, weight, value in
                         zip((1., -1., -1., -1.), self.weights, values)))


def rank_candidates(candidates, policy, config):
    """Return a deterministic order; tie breakers do not change the objective."""
    if policy not in ('nearest', 'gain', 'balanced'):
        raise ValueError('unknown comparison policy')
    for row in candidates:
        row['normalized'] = config.normalized(row['gain'], row['path_cost'],
                                               row['risk'], row['revisit'])
        row['score'] = (-row['path_cost'] if policy == 'nearest' else
                        row['gain'] if policy == 'gain' else
                        config.score(row['gain'], row['path_cost'],
                                     row['risk'], row['revisit']))
    return sorted(candidates, key=lambda row: (-row['score'], row['position']))


def _sample_path(start, path):
    """Half-cell sampling only for risk statistics; A* checks motion safety."""
    points = np.asarray([start, *path], float)
    delta = np.diff(points, axis=0)
    length = np.linalg.norm(delta, axis=1)
    moving = length > 1e-8
    if not np.any(moving):
        return points[:1]
    begin, delta = points[:-1][moving], delta[moving]
    count = np.maximum(1, np.ceil(2.*length[moving]).astype(int))
    # A* routes contain many one-cell edges. Batch their samples instead of
    # allocating a NumPy array in a Python loop for every half-cell sample.
    offsets = np.repeat(np.cumsum(count)-count, count)
    fractions = (np.arange(int(count.sum()))-offsets+1)/np.repeat(count, count)
    samples = np.repeat(begin, count, axis=0)+np.repeat(delta, count, axis=0)*fractions[:, None]
    return np.vstack((points[0], samples))


def _route_features(position, start, path, clearance, recent_cells, radius=3.):
    """Endpoint/path proximity risk and finite-window visited-route fraction.

    Risk uses distance to observed obstacles (and map bounds), not unknown
    truth. A capped local visit field keeps the penalty in [0,1]; repeated
    traversal cannot make a necessary return route permanently unavailable.
    """
    samples = np.rint(_sample_path(start, path)).astype(int)
    xs, ys = samples[:, 0], samples[:, 1]
    proximity = np.clip((radius-clearance[ys, xs])/radius, 0., 1.)
    x, y = position
    endpoint = np.clip((radius-clearance[y, x])/radius, 0., 1.)
    risk = .5*float(endpoint)+.5*float(proximity.mean())
    repeat = np.asarray([min(3, recent_cells.get((int(x), int(y)), 0))/3.
                         for x, y in samples])
    near = [min(3, count)/3. * np.exp(-((x-position[0])**2+(y-position[1])**2)/2.)
            for (x, y), count in recent_cells.items()
            if abs(x-position[0]) <= 2 and abs(y-position[1]) <= 2]
    revisit = .5*float(repeat.mean())+.5*max(near, default=0.)
    return risk, revisit


def select_comparison_viewpoint(detector, robot_pos, clusters, grid, sensor, astar,
                                exhaustive=False, allow_low_gain=False):
    """Generate one common reachable candidate set, then apply S1/S2/S3."""
    grid = np.asarray(grid)
    revision = hash(grid.tobytes())
    if revision != detector.revision:
        detector.failed.clear()
        detector.revision = revision
    detector._grid = grid
    detector._access_root = tuple(np.rint(robot_pos).astype(int))
    detector.best_path, detector.planned_views = [], []
    detector.last_candidates, detector.last_policy_candidates = [], []
    detector.best_gain = detector.max_gain = detector.deferred_count = 0
    detector.ignored_view_count = 0
    detector.ignored_unknown_cells = set()
    detector.ignored_only = False
    detector.best_kind = None
    detector.selection_exhaustive = bool(exhaustive)
    detector.selection_diagnostics = {
        'policy': detector.policy, 'weights': list(detector.policy_config.weights),
        'normalization_scales': list(detector.policy_config.scales),
        'history_window': detector.history_window,
        'feature_route': 'raw_AStar_route_before_execution_shortcuts',
    }

    def count(reason, amount=1):
        detector.selection_diagnostics[reason] = detector.selection_diagnostics.get(reason, 0)+amount
        detector.decision_counts[reason] = detector.decision_counts.get(reason, 0)+amount

    if not len(clusters):
        return None
    band = max(detector.standoff, float(sensor.range))
    distance = detector._distances(np.concatenate(clusters), grid.shape, int(np.ceil(band)))
    # Distance to a known blocked cell center minus its half-width is a
    # reproducible proximity proxy. Actual footprint safety belongs to A*.
    clearance = np.maximum(0., distance_transform_edt(
        np.pad(grid != 1, 1, constant_values=False))[1:-1, 1:-1]-.5)
    preferred = 0. if exhaustive else float(detector.clearance)
    safe = ((grid == 0) & (clearance >= preferred) & (distance <= band) &
            (distance >= (0. if exhaustive else detector.standoff)))
    bins = {}
    for y, x in np.argwhere(safe):
        point = (int(x), int(y))
        count('candidates_considered')
        if np.linalg.norm(np.asarray(point)-robot_pos) <= 1e-5:
            count('current_position')
            continue
        if point in detector.failed:
            count('previously_failed')
            continue
        if detector._observed_views.get(point) == detector._local_signature(point, grid):
            count('unchanged_view')
            continue
        cells = detector.relevant_observations(point, grid, sensor)
        if not len(cells):
            count('zero_gain')
            continue
        key = point if exhaustive else (x//2, y//2)
        # Geometric thinning is independent of policy, gain, and travel cost.
        # Prefer the safest representative, then use coordinate tie-breaking.
        choice = (-float(clearance[y, x]), point)
        if key not in bins or choice < bins[key][0]:
            bins[key] = (choice, point, cells)

    candidates = []
    for _, point, cells in bins.values():
        path = astar.search(robot_pos, point, grid)
        if not path:
            detector.failed.add(point)
            count('astar_unreachable')
            continue
        # A* already validates the configured footprint, the start/goal
        # connectors and every cardinal edge. Use that SAME route for all
        # decision features, as specified by the comparison protocol. Running
        # all-pairs shortcut checks for every discarded candidate is both
        # redundant and quadratic in its path length.
        path_cost = astar.path_length(robot_pos, path)
        if path_cost <= 1e-5:
            count('zero_length_route')
            continue
        gain = len(cells)
        detector.max_gain = max(detector.max_gain, gain)
        residual = detector.residual_observations(cells, grid)
        if residual and not allow_low_gain:
            detector.ignored_view_count += 1
            detector.ignored_unknown_cells.update(int(cell) for cell in cells)
            count('tiny_residual')
            continue
        risk, revisit = _route_features(point, robot_pos, path, clearance,
                                        detector.recent_cells)
        candidates.append(dict(position=point, gain=gain,
                               path_cost=path_cost, execution_path_cost=None,
                               risk=risk, revisit=revisit, path=path,
                               kind='recovery' if residual else 'productive'))

    detector.deferred_count = detector.ignored_view_count
    detector.ignored_only = bool(detector.ignored_view_count and not candidates)
    count('reachable_candidates', len(candidates))
    decision_policy = getattr(detector, 'decision_policy', None)
    if decision_policy is None:
        ranked = rank_candidates(candidates, detector.policy, detector.policy_config)
    elif not candidates:
        ranked = []
    else:
        # Learning chooses among the SAME belief-map candidates used by the
        # comparison policies. It cannot change a path or bypass A* safety.
        # Preserve generation order: the returned index refers to this list,
        # never to a subsequently heuristic-ranked or filtered list.
        selected_index = decision_policy.select(
            robot_pos=robot_pos, candidates=candidates, grid=grid,
            sensor=sensor, detector=detector, astar=astar)
        if (isinstance(selected_index, (bool, np.bool_)) or
                not isinstance(selected_index, (int, np.integer)) or
                not 0 <= int(selected_index) < len(candidates)):
            raise ValueError('decision_policy.select must return a valid candidate index')
        selected_index = int(selected_index)
        selected = candidates[selected_index]
        selected['candidate_index'] = selected_index
        ranked = [selected]
        detector.selection_diagnostics.update(
            decision_policy=getattr(decision_policy, 'name', type(decision_policy).__name__),
            learned_candidate_index=selected_index, heuristic_motion_fallback=False)
    detector.last_policy_candidates = [{key: value for key, value in row.items() if key != 'path'}
                                       for row in (ranked if decision_policy is None else candidates)]
    for index, selected in enumerate(ranked):
        # Only the selected candidate needs a continuous shortcut route.
        # Keep this check even though the demo also checks execution, so the
        # standalone detector never returns a target with no safe progress.
        executable = astar.smooth_path(robot_pos, selected['path'], grid)
        count('selected_route_checks')
        if len(executable) < 2 or not astar.path_is_free(robot_pos, executable, grid):
            detector.failed.add(selected['position'])
            count('unsafe_motion')
            continue
        detector.best_path = selected['path']
        detector.best_gain = selected['gain']
        detector.best_kind = selected['kind']
        detector.planned_views = [selected['position']]
        detector.last_candidates = [{key: value for key, value in selected.items() if key != 'path'}]
        detector.last_candidates[0]['execution_path_cost'] = astar.path_length(robot_pos, executable)
        detector.selection_diagnostics['selected'] = detector.last_candidates[0]
        return np.asarray(selected['position'], float)
    return None
