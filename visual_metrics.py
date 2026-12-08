"""Truthful, sensor-history-only metrics for live inspection and replay.

No environment or complete map is accepted by this module. The optional
coverage benchmark is an explicitly post-run reference, never information
available to the online planner. In particular, start-to-goal shortest distance
is not a valid substitute for a full-coverage exploration reference.
"""

from bisect import bisect_right

import numpy as np


def _positive_number(value):
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if np.isfinite(number) and number > 1e-9 else None


def _segment_cells(a, b, shape):
    """Rasterize the actual continuous segment with cell-center coordinates.

    Split at every half-integer grid boundary and inspect each open interval.
    This does not miss a short corner crossing as fixed-distance samples can.
    A zero-width contact with the corner of a neighbouring cell is not a visit.
    Endpoint rounding matches the simulator's NumPy rounding convention.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    delta = b - a
    times = [0., 1.]
    for axis in (0, 1):
        if abs(delta[axis]) <= 1e-12:
            continue
        low, high = sorted((a[axis], b[axis]))
        boundaries = np.arange(np.floor(low - .5) + 1,
                               np.ceil(high - .5)) + .5
        times.extend(((boundaries - a[axis]) / delta[axis]).tolist())
    times = np.unique(times)
    samples = np.concatenate(([0.], (times[:-1] + times[1:]) * .5, [1.]))
    cells = np.rint(a + samples[:, None] * delta).astype(np.int64)
    height, width = shape
    inside = ((cells[:, 0] >= 0) & (cells[:, 0] < width)
              & (cells[:, 1] >= 0) & (cells[:, 1] < height))
    cells = cells[inside]
    return np.unique(cells[:, 1] * width + cells[:, 0])


class ReplayAnalysis:
    """Incremental metrics over immutable, append-only history frames.

    Freshness is time since the robot physically passed through a cell, in
    recorded control steps, *not* time since a lidar ray observed it. Sparse
    checkpoints support backward scrubbing without a map copy for every frame.
    """

    CHECKPOINT_INTERVAL = 64

    def __init__(self, history):
        self.history = history
        self._shape = (history.size, history.size)
        self._events = []
        self._changes = []
        self._last_visits = np.full(self._shape, -1, dtype=np.int64)
        self._checkpoints = {-1: self._last_visits.copy()}
        self._checkpoint_indices = [-1]
        self._freshness_index = None
        self._freshness_cache = None

    def _index(self, index):
        if index is None:
            return len(self.history.frames) - 1
        if isinstance(index, (bool, np.bool_)):
            raise IndexError('frame index must be an integer')
        try:
            converted = int(index)
        except (TypeError, ValueError, OverflowError) as exc:
            raise IndexError('frame index must be an integer') from exc
        if converted != index or not 0 <= converted < len(self.history.frames):
            raise IndexError('frame index is outside the history')
        return converted

    def _ensure_indexed(self, index):
        frames = self.history.frames
        while len(self._events) <= index:
            i = len(self._events)
            frame = frames[i]
            previous = frames[i - 1] if i else frame
            cells = _segment_cells(previous.robot, frame.robot, self._shape)
            self._events.append(cells)
            self._last_visits.flat[cells] = frame.step
            if i and previous.stage != frame.stage:
                self._changes.append(dict(index=i, step=int(frame.step),
                                          from_stage=int(previous.stage),
                                          to_stage=int(frame.stage)))
            if (i + 1) % self.CHECKPOINT_INTERVAL == 0:
                self._checkpoints[i] = self._last_visits.copy()
                self._checkpoint_indices.append(i)

    def freshness(self, index=None):
        """Return cell ages at ``index``; -1 denotes never physically visited.

        Ages for travel between two recorded positions use the arrival frame's
        step because the archive does not record sub-step movement timestamps.
        The result is independent of later frames, even after a backward seek.
        """
        index = self._index(index)
        if index < 0:
            return np.full(self._shape, -1., dtype=float)
        if self._freshness_index == index:
            return self._freshness_cache.copy()
        self._ensure_indexed(index)
        if index == len(self._events) - 1:
            visits = self._last_visits
        else:
            checkpoint = self._checkpoint_indices[
                bisect_right(self._checkpoint_indices, index) - 1]
            visits = self._checkpoints[checkpoint].copy()
            for i in range(checkpoint + 1, index + 1):
                visits.flat[self._events[i]] = self.history.frames[i].step
        ages = np.full(self._shape, -1., dtype=float)
        visited = visits >= 0
        ages[visited] = self.history.frames[index].step - visits[visited]
        self._freshness_index, self._freshness_cache = index, ages
        return ages.copy()

    def stage_changes(self, index=None):
        """Actual stage transitions through the selected frame, no extrapolation."""
        index = self._index(index)
        self._ensure_indexed(index)
        return [dict(change) for change in self._changes if change['index'] <= index]

    def range_summary(self, start_index, end_index, cell=None):
        """Summarize an inclusive time range, including actual scan records.

        ``steps`` is a (first_step, last_step) tuple. ``newly_known_cells`` counts
        unique cells unknown in the first selected frame that become known
        later in the range. Stage changes are between frames *inside* the range.
        Path length is the difference between its recorded endpoint lengths.
        No scan from outside the selected range is used for cell inspection.
        """
        start_index, end_index = self._index(start_index), self._index(end_index)
        if min(start_index, end_index) < 0:
            raise IndexError('cannot select a range from an empty history')
        if end_index < start_index:
            start_index, end_index = end_index, start_index
        if cell is not None:
            coordinates = np.asarray(cell)
            if (coordinates.shape != (2,) or not np.all(np.isfinite(coordinates))
                    or np.any(coordinates != np.floor(coordinates))):
                raise ValueError('cell must be an integer (x, y) pair')
            x, y = coordinates.astype(int)
            if not (0 <= x < self._shape[1] and 0 <= y < self._shape[0]):
                raise ValueError('cell must be inside the map')
            cell = (int(x), int(y))
        frames = self.history.frames[start_index:end_index + 1]
        first, last = frames[0], frames[-1]
        newly_known = np.zeros(self._shape, dtype=bool)
        observations = []
        scan_frame_count = observation_count = 0
        for offset, frame in enumerate(frames):
            if offset:
                newly_known |= (first.grid == -1) & (frame.grid != -1)
            scan = np.asarray(frame.scan)
            scan_frame_count += int(len(scan) > 0)
            observation_count += len(scan)
            if cell is None or not len(scan):
                continue
            matched = scan[(scan[:, 0] == cell[0]) & (scan[:, 1] == cell[1])]
            for row in matched:
                observations.append(dict(index=start_index + offset,
                                         step=int(frame.step),
                                         robot=np.asarray(frame.robot).tolist(),
                                         value=int(row[2])))
        changes = [change for change in self.stage_changes(end_index)
                   if start_index < change['index']]
        return dict(start_index=start_index, end_index=end_index,
                    steps=(int(first.step), int(last.step)), frame_count=len(frames),
                    path_length_delta=float(last.path_length - first.path_length),
                    elapsed_delta=float(last.elapsed - first.elapsed),
                    newly_known_cells=int(newly_known.sum()), stage_changes=changes,
                    selected_cell=cell, selected_cell_observations=observations,
                    scan_frame_count=scan_frame_count,
                    observation_count=observation_count)

    def path_comparison(self, index=None):
        """Cumulative route length / post-run full-coverage reference curve.

        This is not a prefix efficiency measure: an unfinished run naturally
        has a small numerator. ``final_ratio`` is populated only at the actual
        last frame and only for verified complete, goal-reaching coverage tasks.
        Discrete-model optimality is never labelled continuous-motion optimality.
        """
        index = self._index(index)
        frames = self.history.frames[:index + 1]
        result = dict(steps=np.array([f.step for f in frames], dtype=np.int64),
                      ratios=np.full(len(frames), np.nan),
                      label='Post-run cumulative actual / full-coverage reference',
                      note='No post-run full-coverage reference is available.',
                      reference_length=None, lower_bound=None, final_ratio=None,
                      comparable=False, optimal_proven=False)
        metadata = getattr(self.history, 'analysis', {})
        benchmark = metadata.get('coverage_benchmark') if isinstance(metadata, dict) else None
        if not isinstance(benchmark, dict):
            return result
        reference = _positive_number(benchmark.get('reference_path_length'))
        lower = _positive_number(benchmark.get('continuous_lower_bound'))
        result['lower_bound'] = lower
        if reference is None:
            result['note'] = ('No positive full-coverage reference length is available '
                              f'({benchmark.get("status", "unavailable")}).')
            return result
        if benchmark.get('reference_coverage') != 1.:
            result['note'] = 'Reference coverage is not verified complete; no ratio is shown.'
            return result
        result['reference_length'] = reference
        result['ratios'] = np.array([f.path_length / reference for f in frames])
        proven = (benchmark.get('status') == 'optimal_proven'
                  and _positive_number(benchmark.get('optimal_path_length')) is not None
                  and np.isclose(float(benchmark['optimal_path_length']), reference))
        result['optimal_proven'] = bool(proven)
        if proven:
            result['label'] = 'Post-run cumulative actual / proven full-coverage optimum'
        else:
            result['label'] = 'Post-run cumulative actual / approximate full-coverage reference'
        result['note'] = ('Offline reference; partial-frame ratios below 1 do not indicate '
                          'better efficiency. ')
        complete = (benchmark.get('comparable') is True
                    and benchmark.get('actual_coverage') == 1.)
        at_end = bool(frames) and index == len(self.history.frames) - 1
        if complete and at_end:
            actual = benchmark.get('actual_path_length')
            if actual is not None:
                try:
                    complete = bool(np.isclose(float(actual), frames[-1].path_length))
                except (TypeError, ValueError, OverflowError):
                    complete = False
        result['comparable'] = bool(complete and at_end)
        if result['comparable']:
            result['final_ratio'] = float(result['ratios'][-1])
            result['note'] += ('Final tasks have the same complete radar coverage and goal. '
                               + ('The full-coverage optimum is proven.' if proven else
                                  'The reference is feasible, not a proven global optimum.'))
        elif not complete:
            result['note'] += ('Actual full coverage and goal completion are not both verified; '
                               'the ratio is not a comparable efficiency score.')
        else:
            result['note'] += 'Select the final frame to inspect the completed-task ratio.'
        return result
