"""Sensor-only snapshots for the live dashboard and deterministic replay.

The archive contains numeric NumPy arrays only and never requires pickle.
Maps are saved one frame at a time into compressed NPY entries, so writing a
long run does not need a second stacked copy of every map. Confidence remains
float32 on disk; there is no float16 quantisation.
"""

from dataclasses import dataclass
import json
from pathlib import Path
import zipfile

import numpy as np


@dataclass(frozen=True)
class HistoryFrame:
    step: int
    robot: np.ndarray
    grid: np.ndarray
    confidence: np.ndarray
    observation_count: np.ndarray
    scan: np.ndarray
    planned_path: np.ndarray
    frontiers: np.ndarray
    target: object
    mode: str
    stage: int
    coverage: float
    elapsed: float
    path_length: float
    heading: float = 0.0


def _readonly(array, dtype=None):
    result = np.array(array, dtype=dtype, copy=True, order='C')
    result.flags.writeable = False
    return result


def _finite(array, name):
    if not np.all(np.isfinite(array)):
        raise ValueError(f'{name} must contain only finite numbers')


def _integer(value, name, minimum=0):
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f'{name} must be an integer')
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'{name} must be an integer') from exc
    if parsed != value or parsed < minimum or parsed > np.iinfo(np.int64).max:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return parsed


def _nonnegative(value, name):
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must be a finite nonnegative number') from exc
    if not np.isfinite(result) or result < 0:
        raise ValueError(f'{name} must be a finite nonnegative number')
    return result


def _heading(value):
    try:
        result = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError('heading must be a finite angle in radians') from exc
    if not np.isfinite(result):
        raise ValueError('heading must be a finite angle in radians')
    return result


def _motion_heading(previous_robot, robot, previous_heading):
    delta = np.asarray(robot) - np.asarray(previous_robot)
    if np.linalg.norm(delta) <= 1e-8:
        return previous_heading
    return float(np.arctan2(delta[1], delta[0]))


def _analysis_copy(mapping):
    """Copy scalar-only JSON metadata; routes and grids never belong here.

    Nested dictionaries group benchmark metrics. Lists, NumPy values, tuples
    and arbitrary objects are deliberately rejected instead of serialised.
    """
    if type(mapping) is not dict:
        raise ValueError('analysis must be a dictionary of JSON-native scalars')
    ancestors = set()

    def visit(value, depth):
        if depth > 32:
            raise ValueError('analysis metadata is too deeply nested')
        kind = type(value)
        if kind is dict:
            if id(value) in ancestors:
                raise ValueError('analysis metadata contains a cycle')
            ancestors.add(id(value))
            try:
                result = {}
                for key, item in value.items():
                    if type(key) is not str:
                        raise ValueError('analysis keys must be strings')
                    result[key] = visit(item, depth + 1)
                return result
            finally:
                ancestors.remove(id(value))
        if value is None or kind in (str, bool, int):
            return value
        if kind is float and np.isfinite(value):
            return value
        raise ValueError('analysis values must be finite JSON-native scalars or dictionaries')

    return visit(mapping, 0)


def _reject_json_constant(value):
    raise ValueError(f'analysis JSON contains non-finite number: {value}')


def _position(value, name, size):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (2,):
        raise ValueError(f'{name} must have shape (2,)')
    _finite(result, name)
    if np.any(result < 0) or np.any(result >= size):
        raise ValueError(f'{name} must be inside the map')
    return _readonly(result)


def _points(value, name, size, columns=2, integer=False):
    raw = np.asarray(value)
    if raw.size == 0 and raw.shape == (0,):
        raw = np.empty((0, columns))
    if raw.ndim != 2 or raw.shape[1] != columns:
        raise ValueError(f'{name} must have shape (N, {columns})')
    _finite(raw, name)
    if integer and np.any(raw != np.floor(raw)):
        raise ValueError(f'{name} must contain integers')
    if np.any(raw[:, :2] < 0) or np.any(raw[:, :2] >= size):
        raise ValueError(f'{name} coordinates must be inside the map')
    if columns == 3 and np.any(~np.isin(raw[:, 2], [-1, 0, 1, 2, 3])):
        raise ValueError(f'{name} has invalid occupancy values')
    return _readonly(raw, np.int32 if integer else np.float64)


def _write_array(archive, name, value):
    with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
        np.lib.format.write_array(stream, np.asarray(value), allow_pickle=False)


def _write_rows(archive, name, shape, dtype, arrays):
    """Write an NPY tensor from rows/chunks, without an aggregate tensor."""
    dtype = np.dtype(dtype)
    with archive.open(name + '.npy', 'w', force_zip64=True) as stream:
        np.lib.format.write_array_header_1_0(stream, {
            'descr': np.lib.format.dtype_to_descr(dtype),
            'fortran_order': False,
            'shape': tuple(shape),
        })
        for value in arrays:
            row = np.asarray(value, dtype=dtype, order='C')
            stream.write(row.tobytes(order='C'))


class ExplorationHistory:
    """Immutable belief snapshots, with no dependency on the true maze map."""

    FORMAT_VERSION = 2
    _REQUIRED_V1 = {
        'format_version', 'size', 'start', 'goal', 'cell_size', 'steps',
        'robots', 'grids', 'confidence', 'observation_count', 'scans',
        'scan_offsets', 'planned_paths', 'planned_path_offsets', 'frontiers',
        'frontier_offsets', 'targets', 'has_target', 'mode_bytes',
        'mode_offsets', 'stages', 'coverage', 'elapsed', 'path_length',
    }
    _REQUIRED = _REQUIRED_V1 | {'headings', 'analysis_bytes'}

    def __init__(self, size, start, goal, cell_size=0.5):
        self.size = _integer(size, 'size', 1)
        if self.size > np.iinfo(np.int32).max:
            raise ValueError('size exceeds supported coordinate range')
        self.start = _position(start, 'start', self.size)
        self.goal = _position(goal, 'goal', self.size)
        self.cell_size = _nonnegative(cell_size, 'cell_size')
        if self.cell_size == 0:
            raise ValueError('cell_size must be positive')
        self.frames = []
        self.analysis = {}

    def __len__(self):
        return len(self.frames)

    def append(self, *, step, robot, grid, confidence, observation_count,
               scan, planned_path, frontiers, target, mode, stage,
               elapsed, path_length, coverage=None, heading=None):
        """Copy one observation; later changes to live arrays cannot leak in."""
        step = _integer(step, 'step')
        stage = _integer(stage, 'stage')
        elapsed = _nonnegative(elapsed, 'elapsed')
        path_length = _nonnegative(path_length, 'path_length')
        if self.frames:
            previous = self.frames[-1]
            if (step < previous.step or elapsed < previous.elapsed
                    or path_length < previous.path_length):
                raise ValueError('step, elapsed and path_length must not decrease')
        if not isinstance(mode, str) or not mode:
            raise ValueError('mode must be a nonempty string')
        # Validate before narrowing to int8 / uint32, which could hide overflow.
        shape = (self.size, self.size)
        raw_grid = np.asarray(grid)
        if raw_grid.shape != shape or np.any(~np.isin(raw_grid, [-1, 0, 1, 2, 3])):
            raise ValueError('grid must have map shape and occupancy values -1..3')
        raw_confidence = np.asarray(confidence, dtype=np.float32)
        if raw_confidence.shape != shape:
            raise ValueError('confidence must have map shape')
        _finite(raw_confidence, 'confidence')
        if np.any(raw_confidence < 0) or np.any(raw_confidence > 1):
            raise ValueError('confidence must be between 0 and 1')
        raw_count = np.asarray(observation_count)
        if raw_count.shape != shape:
            raise ValueError('observation_count must have map shape')
        _finite(raw_count, 'observation_count')
        if (np.any(raw_count < 0) or np.any(raw_count != np.floor(raw_count))
                or np.any(raw_count > np.iinfo(np.uint32).max)):
            raise ValueError('observation_count must contain uint32 counts')
        if coverage is None:
            coverage = float(np.mean(raw_grid != -1))
        coverage = _nonnegative(coverage, 'coverage')
        if coverage > 1:
            raise ValueError('coverage must be between 0 and 1')
        stored_robot = _position(robot, 'robot', self.size)
        if heading is None:
            heading = (0.0 if not self.frames else _motion_heading(
                self.frames[-1].robot, stored_robot, self.frames[-1].heading))
        else:
            heading = _heading(heading)
        stored_confidence = np.array(raw_confidence, copy=True)
        stored_confidence[raw_grid == -1] = 0.0
        stored_confidence.flags.writeable = False
        frame = HistoryFrame(
            step=step,
            robot=stored_robot,
            grid=_readonly(raw_grid, np.int8),
            confidence=stored_confidence,
            observation_count=_readonly(raw_count, np.uint32),
            scan=_points(scan, 'scan', self.size, columns=3, integer=True),
            planned_path=_points(planned_path, 'planned_path', self.size),
            frontiers=_points(frontiers, 'frontiers', self.size),
            target=None if target is None else _position(target, 'target', self.size),
            mode=mode, stage=stage, coverage=coverage, elapsed=elapsed,
            path_length=path_length, heading=heading,
        )
        self.frames.append(frame)
        return frame

    def set_analysis(self, mapping):
        """Replace post-run scalar analysis without retaining caller objects.

        This is presentation-only metadata, separate from every sensor frame.
        It accepts nested dicts with finite JSON-native scalar leaves, never
        true-map arrays, reference routes or other sequences.
        """
        self.analysis = _analysis_copy(mapping)

    def trajectory(self, index=None):
        """Return robot positions through the selected frame, inclusive."""
        if index is None:
            end = len(self.frames)
        else:
            index = _integer(index, 'index')
            if index >= len(self.frames):
                raise IndexError('history frame index out of range')
            end = index + 1
        if end == 0:
            return np.empty((0, 2), dtype=np.float64)
        return np.asarray([frame.robot for frame in self.frames[:end]], dtype=np.float64)

    def save(self, path):
        """Persist exact snapshots in a numeric NPZ archive (no pickle)."""
        path = Path(path)
        count = len(self.frames)
        # Validate before opening/truncating the destination, including direct
        # edits callers may have made to the public analysis dictionary.
        analysis_bytes = json.dumps(_analysis_copy(self.analysis),
                                    ensure_ascii=False, allow_nan=False,
                                    separators=(',', ':')).encode('utf-8')
        # Open the exact requested filename, rather than silently appending .npz.
        with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED,
                             compresslevel=4, allowZip64=True) as archive:
            for name, value in (
                ('format_version', np.int64(self.FORMAT_VERSION)),
                ('size', np.int64(self.size)), ('start', self.start),
                ('goal', self.goal), ('cell_size', np.float64(self.cell_size)),
                ('analysis_bytes', np.frombuffer(analysis_bytes, dtype=np.uint8)),
            ):
                _write_array(archive, name, value)
            for name, attribute, dtype in (
                ('steps', 'step', np.int64), ('stages', 'stage', np.int64),
                ('coverage', 'coverage', np.float64),
                ('elapsed', 'elapsed', np.float64),
                ('path_length', 'path_length', np.float64),
                ('headings', 'heading', np.float64),
            ):
                _write_array(archive, name, np.asarray(
                    [getattr(f, attribute) for f in self.frames], dtype=dtype))
            for name, attribute, dtype, tail_shape in (
                ('robots', 'robot', np.float64, (2,)),
                ('grids', 'grid', np.int8, (self.size, self.size)),
                ('confidence', 'confidence', np.float32, (self.size, self.size)),
                ('observation_count', 'observation_count', np.uint32,
                 (self.size, self.size)),
            ):
                _write_rows(archive, name, (count, *tail_shape), dtype,
                            (getattr(f, attribute) for f in self.frames))
            for name, attribute, offset_name, columns, dtype in (
                ('scans', 'scan', 'scan_offsets', 3, np.int32),
                ('planned_paths', 'planned_path', 'planned_path_offsets', 2, np.float64),
                ('frontiers', 'frontiers', 'frontier_offsets', 2, np.float64),
            ):
                offsets = np.zeros(count + 1, dtype=np.int64)
                for i, frame in enumerate(self.frames):
                    offsets[i + 1] = offsets[i] + len(getattr(frame, attribute))
                _write_array(archive, offset_name, offsets)
                _write_rows(archive, name, (int(offsets[-1]), columns), dtype,
                            (getattr(f, attribute) for f in self.frames))
            has_target = np.asarray([f.target is not None for f in self.frames],
                                    dtype=np.uint8)
            _write_array(archive, 'has_target', has_target)
            _write_rows(archive, 'targets', (count, 2), np.float64,
                        (f.target if f.target is not None else np.zeros(2)
                         for f in self.frames))
            modes = [f.mode.encode('utf-8') for f in self.frames]
            offsets = np.zeros(count + 1, dtype=np.int64)
            for i, mode in enumerate(modes):
                offsets[i + 1] = offsets[i] + len(mode)
            _write_array(archive, 'mode_offsets', offsets)
            _write_rows(archive, 'mode_bytes', (int(offsets[-1]),), np.uint8,
                        (np.frombuffer(mode, dtype=np.uint8) for mode in modes))
        return path

    @classmethod
    def load(cls, path):
        """Load and validate a replay, rejecting malformed data and objects."""
        try:
            with np.load(path, allow_pickle=False) as archive:
                version_array = archive['format_version']
                if version_array.shape != () or version_array.dtype.kind not in 'iu':
                    raise ValueError('format_version: unexpected shape or dtype')
                version = version_array.item()
                if version not in (1, cls.FORMAT_VERSION):
                    raise ValueError(f'unsupported history format version: {version}')
                required = cls._REQUIRED_V1 if version == 1 else cls._REQUIRED
                if set(archive.files) != required:
                    raise ValueError('missing or unexpected history arrays')
                arrays = {name: archive[name] for name in required}
            return cls._from_arrays(arrays)
        except (OSError, EOFError, TypeError, KeyError, zipfile.BadZipFile,
                UnicodeError, OverflowError, ValueError) as exc:
            raise ValueError(f'Invalid exploration history: {exc}') from exc

    @classmethod
    def _from_arrays(cls, arrays):
        def checked(name, shape, kind, dtype=None):
            value = arrays[name]
            if value.shape != tuple(shape) or value.dtype.kind not in kind:
                raise ValueError(f'{name}: unexpected shape or dtype')
            _finite(value, name)
            if dtype is not None and value.dtype != np.dtype(dtype):
                raise ValueError(f'{name}: expected dtype {np.dtype(dtype)}')
            value.flags.writeable = False
            return value

        version = checked('format_version', (), 'iu').item()
        if version not in (1, cls.FORMAT_VERSION):
            raise ValueError(f'unsupported history format version: {version}')
        size = checked('size', (), 'iu').item()
        start = checked('start', (2,), 'f')
        goal = checked('goal', (2,), 'f')
        cell_size = checked('cell_size', (), 'f').item()
        history = cls(size, start, goal, cell_size)
        if version >= 2:
            raw_analysis = arrays['analysis_bytes']
            if raw_analysis.ndim != 1:
                raise ValueError('analysis_bytes must be a vector')
            raw_analysis = checked('analysis_bytes', raw_analysis.shape, 'u', np.uint8)
            history.set_analysis(json.loads(raw_analysis.tobytes().decode('utf-8'),
                                            parse_constant=_reject_json_constant))
        steps = arrays['steps']
        if steps.ndim != 1:
            raise ValueError('steps must be a vector')
        count = len(steps)
        steps = checked('steps', (count,), 'iu')
        stages = checked('stages', (count,), 'iu')
        if np.any(steps < 0) or np.any(stages < 0):
            raise ValueError('steps and stages must be nonnegative')
        coverage = checked('coverage', (count,), 'f')
        elapsed = checked('elapsed', (count,), 'f')
        path_length = checked('path_length', (count,), 'f')
        if np.any(coverage < 0) or np.any(coverage > 1):
            raise ValueError('coverage must be between 0 and 1')
        for name, values in (('steps', steps), ('elapsed', elapsed),
                             ('path_length', path_length)):
            if np.any(values < 0) or np.any(values[1:] < values[:-1]):
                raise ValueError(f'{name} must be nonnegative and nondecreasing')
        robots = checked('robots', (count, 2), 'f')
        if version >= 2:
            headings = checked('headings', (count,), 'f')
        else:
            # Legacy recordings contained positions only. Infer orientation
            # from each nonzero movement, carrying it through stationary scans.
            headings = np.zeros(count, dtype=np.float64)
            for i in range(1, count):
                headings[i] = _motion_heading(robots[i-1], robots[i], headings[i-1])
        targets = checked('targets', (count, 2), 'f')
        has_target = checked('has_target', (count,), 'bu')
        if np.any(~np.isin(has_target, [0, 1])):
            raise ValueError('has_target must contain only 0 or 1')
        for name, points in (('robots', robots),
                             ('targets', targets[has_target.astype(bool)])):
            if np.any(points < 0) or np.any(points >= size):
                raise ValueError(f'{name} coordinates outside map')
        shape = (count, size, size)
        grids = checked('grids', shape, 'i', np.int8)
        confidence = checked('confidence', shape, 'f', np.float32)
        counts = checked('observation_count', shape, 'u', np.uint32)
        if np.any(~np.isin(grids, [-1, 0, 1, 2, 3])):
            raise ValueError('invalid grid occupancy value')
        if np.any(confidence < 0) or np.any(confidence > 1):
            raise ValueError('confidence must be between 0 and 1')
        # Avoid constructing a full history-sized boolean indexing copy.
        for i in range(count):
            if np.any(confidence[i][grids[i] == -1] != 0):
                raise ValueError('unknown cells cannot carry occupancy confidence')

        def ragged(name, offset_name, columns, kind, dtype=None):
            values = arrays[name]
            if columns is None:
                shape = (len(values),) if values.ndim else (-1,)
            else:
                shape = (len(values), columns) if values.ndim else (-1, columns)
            values = checked(name, shape, kind, dtype)
            offsets = checked(offset_name, (count + 1,), 'iu')
            if (offsets[0] != 0 or offsets[-1] != len(values)
                    or np.any(offsets < 0) or np.any(offsets[1:] < offsets[:-1])
                    or np.any(offsets > len(values))):
                raise ValueError(f'{offset_name}: invalid ragged indices')
            if columns is not None:
                if np.any(values[:, :2] < 0) or np.any(values[:, :2] >= size):
                    raise ValueError(f'{name}: coordinates outside map')
                if columns == 3 and np.any(~np.isin(values[:, 2], [-1, 0, 1, 2, 3])):
                    raise ValueError('scans contain invalid occupancy values')
            return values, offsets

        scans, scan_offsets = ragged('scans', 'scan_offsets', 3, 'i', np.int32)
        paths, path_offsets = ragged('planned_paths', 'planned_path_offsets', 2, 'f')
        frontiers, frontier_offsets = ragged('frontiers', 'frontier_offsets', 2, 'f')
        mode_bytes, mode_offsets = ragged('mode_bytes', 'mode_offsets', None, 'u', np.uint8)

        for i in range(count):
            mode = mode_bytes[mode_offsets[i]:mode_offsets[i + 1]].tobytes().decode('utf-8')
            if not mode:
                raise ValueError('mode must not be empty')
            # Rows share the already validated readonly backing arrays. Loading
            # 3,000 frames does not make 3,000 additional map copies.
            history.frames.append(HistoryFrame(
                step=int(steps[i]), robot=robots[i], grid=grids[i],
                confidence=confidence[i], observation_count=counts[i],
                scan=scans[scan_offsets[i]:scan_offsets[i + 1]],
                planned_path=paths[path_offsets[i]:path_offsets[i + 1]],
                frontiers=frontiers[frontier_offsets[i]:frontier_offsets[i + 1]],
                target=targets[i] if has_target[i] else None,
                mode=mode, stage=int(stages[i]), coverage=float(coverage[i]),
                elapsed=float(elapsed[i]), path_length=float(path_length[i]),
                heading=float(headings[i]),
            ))
        return history
