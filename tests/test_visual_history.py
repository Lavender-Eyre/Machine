"""Replay snapshots must never expose future sensor knowledge."""

from dataclasses import FrozenInstanceError
from pathlib import Path
import tempfile
import unittest

import numpy as np

from visual_history import ExplorationHistory


class ExplorationHistoryTests(unittest.TestCase):
    def make_history(self):
        return ExplorationHistory(8, [1, 1], [6, 6], cell_size=0.5)

    def sample(self, step=0):
        grid = np.full((8, 8), -1, dtype=np.int8)
        grid[1:4, 1:4] = 0
        grid[2, 3] = 1
        confidence = np.full((8, 8), 0.65, dtype=np.float32)
        count = np.zeros((8, 8), dtype=np.uint32)
        count[grid != -1] = step + 1
        return dict(
            step=step, robot=np.array([1 + step, 1.5]), grid=grid,
            confidence=confidence, observation_count=count,
            scan=np.array([[1, 1, 0], [3, 2, 1]], dtype=np.int32),
            planned_path=np.array([[1 + step, 1.5], [3, 3]], dtype=float),
            frontiers=np.array([[1, 3], [3, 1]], dtype=float),
            target=np.array([3., 3.]), mode='explore', stage=1,
            elapsed=step * 0.75, path_length=float(step),
        )

    def test_snapshots_copy_every_input_and_are_readonly(self):
        history = self.make_history()
        data = self.sample()
        frame = history.append(**data)
        expected = {}
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                expected[key] = getattr(frame, key).copy()
                value[...] = 0
        for key, value in expected.items():
            stored = getattr(frame, key)
            np.testing.assert_array_equal(stored, value)
            with self.assertRaises(ValueError):
                stored.flat[0] = 0
        with self.assertRaises(FrozenInstanceError):
            frame.step = 8
        self.assertEqual(frame.coverage, 9 / 64)
        self.assertTrue(np.all(frame.confidence[frame.grid == -1] == 0))
        self.assertTrue(np.all(frame.confidence[frame.grid != -1] > 0))

    def test_past_frames_and_trajectory_never_show_future(self):
        history = self.make_history()
        data = self.sample()
        past = history.append(**data)
        data['grid'][6, 6] = 0
        data['scan'] = [[6, 6, 0]]
        data.update(step=1, robot=[2, 1.5], elapsed=1, path_length=1)
        future = history.append(**data)
        self.assertEqual(past.grid[6, 6], -1)
        self.assertEqual(past.confidence[6, 6], 0)
        self.assertEqual(future.grid[6, 6], 0)
        self.assertGreater(future.confidence[6, 6], 0)
        np.testing.assert_array_equal(history.trajectory(0), [[1, 1.5]])
        np.testing.assert_array_equal(history.trajectory(), [[1, 1.5], [2, 1.5]])
        trace = history.trajectory()
        trace[:] = 7
        np.testing.assert_array_equal(history.frames[0].robot, [1, 1.5])

    def test_npz_roundtrip_preserves_all_fields_without_pickle(self):
        history = self.make_history()
        history.append(**self.sample())
        data = self.sample(1)
        data.update(scan=[], planned_path=[], frontiers=[], target=None,
                    heading=-3.25,
                    mode='返回起点', stage=3, coverage=0.23456789)
        data['observation_count'][2, 2] = np.iinfo(np.uint32).max
        history.append(**data)
        history.set_analysis({'coverage_benchmark': {'actual_length': 123.25,
                                                     'reference_length': 100.,
                                                     'ratio_comparable': True,
                                                     'optimal_length': None},
                              'status': '返回起点'})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'replay.custom-extension'
            self.assertEqual(history.save(path), path)
            self.assertTrue(path.is_file())
            with np.load(path, allow_pickle=False) as archive:
                for name in archive.files:
                    self.assertIn(archive[name].dtype.kind, 'biuf')
            loaded = ExplorationHistory.load(path)
        self.assertEqual(loaded.size, history.size)
        self.assertEqual(loaded.cell_size, history.cell_size)
        self.assertEqual(loaded.analysis, history.analysis)
        np.testing.assert_array_equal(loaded.start, history.start)
        np.testing.assert_array_equal(loaded.goal, history.goal)
        np.testing.assert_array_equal(loaded.trajectory(), history.trajectory())
        self.assertEqual(len(loaded), len(history))
        for original, restored in zip(history.frames, loaded.frames):
            for name in original.__dataclass_fields__:
                expected, actual = getattr(original, name), getattr(restored, name)
                if isinstance(expected, np.ndarray):
                    np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(actual.dtype, expected.dtype)
                    self.assertFalse(actual.flags.writeable)
                else:
                    self.assertEqual(actual, expected)
        # Loaded frames share one backing tensor per map field, avoiding an
        # additional per-frame deep copy of the archive's arrays.
        self.assertIs(loaded.frames[0].grid.base, loaded.frames[1].grid.base)
        loaded.append(**self.sample(2))
        self.assertEqual(len(loaded), 3)

    def test_empty_history_can_be_saved_loaded_and_extended(self):
        history = self.make_history()
        self.assertEqual(history.trajectory().shape, (0, 2))
        with self.assertRaises(IndexError):
            history.trajectory(0)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'empty.npz'
            history.save(path)
            loaded = ExplorationHistory.load(path)
        self.assertEqual(len(loaded), 0)
        self.assertEqual(loaded.analysis, {})
        self.assertEqual(loaded.trajectory().shape, (0, 2))
        loaded.append(**self.sample())
        self.assertEqual(len(loaded), 1)

    def test_invalid_live_data_is_rejected_without_adding_a_frame(self):
        cases = [
            ('grid', np.zeros((7, 8))),
            ('grid', np.full((8, 8), 256)),
            ('confidence', np.full((8, 8), np.nan)),
            ('confidence', np.full((8, 8), 1.1)),
            ('observation_count', np.full((8, 8), -1)),
            ('observation_count', np.full((8, 8), 2**32)),
            ('observation_count', np.full((8, 8), 0.5)),
            ('scan', [[1.5, 2, 0]]),
            ('scan', [[9, 2, 0]]),
            ('scan', [[1, 2, 7]]),
            ('planned_path', [[1, 2, 3]]),
            ('frontiers', [[-1, 2]]),
            ('robot', [np.nan, 1]),
            ('robot', [8, 1]),
            ('target', [2]),
            ('coverage', 1.01),
            ('elapsed', -1),
            ('path_length', float('inf')),
            ('step', 0.5),
            ('stage', -1),
            ('mode', ''),
            ('heading', float('nan')),
            ('heading', float('inf')),
        ]
        for name, value in cases:
            with self.subTest(name=name, value=str(value)[:40]):
                history = self.make_history()
                data = self.sample()
                data[name] = value
                with self.assertRaises(ValueError):
                    history.append(**data)
                self.assertEqual(len(history), 0)

    def test_time_and_distance_cannot_go_backwards(self):
        history = self.make_history()
        history.append(**self.sample(2))
        for name, value in [('step', 1), ('elapsed', 0), ('path_length', 0)]:
            data = self.sample(3)
            data[name] = value
            with self.subTest(name=name), self.assertRaises(ValueError):
                history.append(**data)
        self.assertEqual(len(history), 1)
        with self.assertRaises(ValueError):
            history.trajectory(-1)
        with self.assertRaises(IndexError):
            history.trajectory(1)

    def test_heading_inference_stationary_inheritance_and_explicit_heading(self):
        history = self.make_history()
        for step, position in enumerate(([1, 1], [1, 2], [1, 2], [2, 2])):
            data = self.sample(step)
            data['robot'] = position
            history.append(**data)
        np.testing.assert_allclose([frame.heading for frame in history.frames],
                                   [0., np.pi / 2, np.pi / 2, 0.])
        data = self.sample(4)
        data.update(robot=[2, 2], heading=3 * np.pi)
        history.append(**data)
        data = self.sample(5)
        data.update(robot=[2, 2])
        history.append(**data)
        # Explicit arrival orientation is not replaced by a displacement or
        # normalised to a different angle; stationary scans preserve it.
        self.assertEqual(history.frames[-2].heading, 3 * np.pi)
        self.assertEqual(history.frames[-1].heading, 3 * np.pi)

    def test_v1_archive_loads_with_inferred_heading_and_empty_analysis(self):
        history = self.make_history()
        for step, position in enumerate(([1, 1], [1, 2], [1, 2], [2, 2])):
            data = self.sample(step)
            data.update(robot=position, heading=-1.)
            history.append(**data)
        history.set_analysis({'status': 'new analysis must not enter v1'})
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'legacy.npz'
            history.save(path)
            with np.load(path, allow_pickle=False) as archive:
                data = {key: archive[key] for key in archive.files
                        if key not in ('headings', 'analysis_bytes')}
            data['format_version'] = np.int64(1)
            np.savez_compressed(path, **data)
            loaded = ExplorationHistory.load(path)
            self.assertEqual(loaded.analysis, {})
            np.testing.assert_allclose([frame.heading for frame in loaded.frames],
                                       [0., np.pi / 2, np.pi / 2, 0.])
            np.testing.assert_array_equal(loaded.trajectory(), history.trajectory())
            # Resaving an old recording upgrades the format without inventing
            # post-run analysis or changing its sensor snapshots.
            loaded.save(path)
            with np.load(path, allow_pickle=False) as archive:
                self.assertEqual(int(archive['format_version']), 2)
            upgraded = ExplorationHistory.load(path)
            self.assertEqual(upgraded.analysis, {})
            np.testing.assert_array_equal(upgraded.frames[0].grid, history.frames[0].grid)

    def test_analysis_accepts_scalar_dicts_and_detaches_caller_data(self):
        history = self.make_history()
        data = {'coverage_benchmark': {'length': 1.25, 'count': 2, 'valid': True,
                                       'unavailable': None}, 'status': '完成'}
        history.set_analysis(data)
        data['coverage_benchmark']['length'] = 99.
        data['status'] = 'mutated'
        self.assertEqual(history.analysis['coverage_benchmark']['length'], 1.25)
        self.assertEqual(history.analysis['status'], '完成')
        history.set_analysis({'status': 'replaced'})
        self.assertEqual(history.analysis, {'status': 'replaced'})

    def test_analysis_rejects_nonfinite_non_json_and_route_or_map_sequences(self):
        history = self.make_history()
        history.set_analysis({'status': 'original'})
        cyclic = {}
        cyclic['self'] = cyclic
        invalid = [None, [], {'bad': np.float64(1.)}, {'bad': np.int64(1)},
                   {'bad': float('nan')}, {'bad': float('inf')},
                   {'bad': (1, 2)}, {'bad': np.zeros((8, 8))},
                   {'reference_path': [[1, 1], [2, 2]]}, {1: 'bad key'},
                   {'bad': object()}, cyclic]
        for value in invalid:
            with self.subTest(value=str(value)[:50]), self.assertRaises(ValueError):
                history.set_analysis(value)
            self.assertEqual(history.analysis, {'status': 'original'})
        # Direct dictionary edits are revalidated before saving, and failure
        # does not truncate an already valid replay file.
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'analysis.npz'
            history.save(path)
            previous = path.read_bytes()
            history.analysis['bad'] = float('nan')
            with self.assertRaises(ValueError):
                history.save(path)
            self.assertEqual(path.read_bytes(), previous)

    def test_invalid_v2_metadata_and_heading_are_rejected_on_load(self):
        history = self.make_history()
        history.append(**self.sample())
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'analysis.npz'
            history.save(path)
            with np.load(path, allow_pickle=False) as archive:
                original = {key: archive[key] for key in archive.files}
            corruptions = [('headings', np.array([float('nan')])),
                           ('headings', np.array([], dtype=float)),
                           ('analysis_bytes', np.array([1.2])),
                           ('analysis_bytes', np.array([[65]], dtype=np.uint8))]
            for content in (b'{"bad":NaN}', b'{"bad":1e999}', b'[]',
                            b'{"path":[[1,1],[2,2]]}', b'not json', b'\xff'):
                corruptions.append(('analysis_bytes', np.frombuffer(content, dtype=np.uint8)))
            for name, value in corruptions:
                data = dict(original)
                data[name] = value
                np.savez_compressed(path, **data)
                with self.subTest(name=name, value=str(value)[:40]), \
                        self.assertRaisesRegex(ValueError, 'Invalid exploration history'):
                    ExplorationHistory.load(path)

    def test_corrupt_archive_rejected_before_replay(self):
        history = self.make_history()
        history.append(**self.sample())
        history.append(**self.sample(1))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'replay.npz'
            history.save(path)
            with np.load(path, allow_pickle=False) as archive:
                original = {name: archive[name] for name in archive.files}
            corruptions = [
                ('format_version', np.array(99)),
                ('size', np.array(7)),
                ('cell_size', np.array(0.)),
                ('start', np.array([-1., 2.])),
                ('steps', np.array([1, 0])),
                ('robots', np.array([[1., 1.], [50., 50.]])),
                ('coverage', np.array([0.5, np.nan])),
                ('elapsed', np.array([1., 0.])),
                ('has_target', np.array([0, 2], dtype=np.uint8)),
                ('scan_offsets', np.array([0, 3, 2])),
                ('planned_path_offsets', np.array([0, 2, 99])),
                ('frontier_offsets', np.array([1, 2, 4])),
                ('mode_offsets', np.array([0, 0, 14])),
                ('mode_bytes', np.full(14, 255, dtype=np.uint8)),
                ('grids', np.zeros((2, 8, 8), dtype=np.float64)),
                ('observation_count', np.zeros((2, 8, 8), dtype=np.int32)),
                ('confidence', np.ones((2, 8, 8), dtype=np.float32)),
                ('scans', np.zeros((4, 3), dtype=object)),
            ]
            for name, value in corruptions:
                data = dict(original)
                data[name] = value
                np.savez_compressed(path, **data)
                with self.subTest(name=name), self.assertRaisesRegex(
                        ValueError, 'Invalid exploration history'):
                    ExplorationHistory.load(path)
            data = dict(original)
            del data['confidence']
            np.savez_compressed(path, **data)
            with self.assertRaises(ValueError):
                ExplorationHistory.load(path)
            path.write_bytes(b'not a numpy archive')
            with self.assertRaises(ValueError):
                ExplorationHistory.load(path)


if __name__ == '__main__':
    unittest.main()
