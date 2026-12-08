"""Optional dense observations remain safe, bounded and visible in datasets."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import demo
from frontier import FrontierDetector
from sensor import RaySensor
from visual_history import ExplorationHistory


class SensorOnlyEnvironment:
    """Simulator facade that forbids online access to the underlying map."""
    def __init__(self, world, allow_offline=False):
        self._world = world
        self.size = world.size
        self.start, self.goal = world.start.copy(), world.goal.copy()
        self.rays, self.map_reads = [], []
        self.allow_offline = allow_offline

    @property
    def map(self):
        if not self.allow_offline:
            raise AssertionError('Online exploration attempted to read the true map')
        self.map_reads.append(len(self.rays))
        return self._world.map

    def reset(self):
        return self.start.copy()

    def raycast(self, pos, direction, maximum):
        observations = self._world.raycast(pos, direction, maximum)
        self.rays.append(tuple(observations))
        return observations


class InitialAuditDetector(FrontierDetector):
    """Exercise an early completion audit, then resume the real planner."""
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.initial_audits = 0

    def select_viewpoint(self, *args, **kwargs):
        if self.initial_audits < 2:
            self.initial_audits += 1
            self.best_path = []
            self.deferred_count = 0
            self.max_gain = 0
            return None
        return super().select_viewpoint(*args, **kwargs)


class DetailIntegrationTests(unittest.TestCase):
    @staticmethod
    def room(allow_offline=False):
        np.random.seed(7)
        world = demo.Maze2D(size=32, dynamic=False, dynamic_walls=False, num_dynamic=0)
        world.map[:] = 1
        world.map[2:-2, 2:-2] = 0
        world.start, world.goal = np.array([10., 10.]), np.array([27., 27.])
        return SensorOnlyEnvironment(world, allow_offline=allow_offline)

    def simulate(self, env, **options):
        scans = []

        class RecordedSensor(RaySensor):
            def scan(self, pos, detail=False):
                first_ray = len(env.rays)
                result = super().scan(pos, detail=detail)
                scans.append(dict(pos=np.asarray(pos).copy(), detail=bool(detail),
                                  ray_count=self.last_ray_count, extra=set(self.last_extra_cells),
                                  observations=list(result), rays=env.rays[first_ray:]))
                return result

        arguments = dict(render=False, manual_goal=False, benchmark=False,
                         max_steps=300, output=None)
        arguments.update(options)
        with patch.object(demo, 'Maze2D', return_value=env), \
                patch.object(demo, 'RaySensor', RecordedSensor), \
                contextlib.redirect_stdout(io.StringIO()):
            result = demo.run(**arguments)
        return result, scans

    def assert_evidence_only(self, scans):
        for scan in scans:
            x, y = np.rint(scan['pos']).astype(int)
            evidence = {(int(x), int(y)): 0}
            for ray in scan['rays']:
                for x, y, value in ray:
                    evidence[(x, y)] = max(evidence.get((x, y), 0), value)
            self.assertEqual({(x, y): value for x, y, value in scan['observations']}, evidence)
            self.assertEqual(len(scan['rays']), scan['ray_count'])

    def test_dense_scans_at_observation_poses_are_once_and_use_only_ray_evidence(self):
        (status, _, dataset), scans = self.simulate(self.room())
        self.assertEqual(status, 'goal_reached')
        detailed = [scan for scan in scans if scan['detail']]
        self.assertTrue(detailed)
        poses = [tuple(np.round(scan['pos'].astype(float), 4)) for scan in detailed]
        self.assertEqual(len(poses), len(set(poses)))
        self.assertEqual(len(detailed), dataset.metrics['detail_scans'])
        self.assertEqual(len(scans), len(dataset.data)+1)
        self.assert_evidence_only(scans)
        new_extra_cells = 0
        for scan, transition in zip(scans[1:], dataset.data):
            before = transition['state'][11:].reshape(32, 32)
            if scan['detail']:
                new_extra_cells += sum(before[y, x] == -1 for x, y in scan['extra'])
            self.assertEqual(scan['ray_count'], 64 if scan['detail'] else 32)
        self.assertEqual(new_extra_cells, dataset.metrics['detail_new_cells'])

    def test_final_local_audit_records_zero_action_new_evidence_and_reward(self):
        with patch.object(demo, 'FrontierDetector', InitialAuditDetector):
            (_, _, dataset), scans = self.simulate(self.room(), max_steps=8)
        self.assertTrue(scans[1]['detail'])
        transition = dataset.data[0]
        np.testing.assert_array_equal(transition['action'], [0., 0.])
        before = transition['state'][11:].reshape(32, 32)
        after = transition['next_state'][11:].reshape(32, 32)
        gained = int(np.sum((before == -1) & (after != -1)))
        self.assertGreater(gained, 0)
        self.assertAlmostEqual(transition['reward'], gained, places=5)
        at_start = [scan for scan in scans if scan['detail'] and
                    np.allclose(scan['pos'], [10., 10.], atol=1e-6)]
        self.assertEqual(len(at_start), 1)
        self.assert_evidence_only(scans)

    def test_disabling_detail_retains_32_rays_and_no_extra_metrics(self):
        (status, _, dataset), scans = self.simulate(self.room(), detail_scan=False)
        self.assertEqual(status, 'goal_reached')
        self.assertFalse(dataset.metrics['detail_scan_enabled'])
        self.assertEqual(dataset.metrics['detail_scans'], 0)
        self.assertEqual(dataset.metrics['detail_new_cells'], 0)
        self.assertTrue(all(not scan['detail'] and scan['ray_count'] == 32 for scan in scans))
        self.assert_evidence_only(scans)

    def test_replay_metadata_and_frame_evidence_match_collected_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            replay = Path(directory) / 'detail.replay.npz'
            with patch.object(demo, 'FrontierDetector', InitialAuditDetector):
                (status, _, dataset), scans = self.simulate(
                    self.room(), max_steps=10, replay_output=replay)
            history = ExplorationHistory.load(replay)
        self.assertEqual(history.analysis['status'], status)
        self.assertEqual(history.analysis['sensor_rays'], 32)
        self.assertEqual(history.analysis['detail_sensor_rays'], 64)
        for field in ('detail_scans', 'detail_new_cells', 'runtime_profile', 'selection_diagnostics'):
            self.assertEqual(history.analysis[field], dataset.metrics[field])
        self.assertEqual(len(history.frames), len(dataset.data)+1)
        for frame, scan in zip(history.frames, scans):
            np.testing.assert_array_equal(frame.scan, scan['observations'])
            np.testing.assert_array_equal(frame.robot, scan['pos'])
        for frame, transition in zip(history.frames[1:], dataset.data):
            np.testing.assert_array_equal(frame.grid, transition['next_state'][11:].reshape(32, 32))
        timings = dataset.metrics['runtime_profile']
        self.assertEqual(timings['sensing']['calls'], len(scans))
        self.assertEqual(timings['mapping']['calls'], len(scans))
        self.assertEqual(timings['recording']['calls'], len(scans))
        self.assertTrue(all(row['total_seconds'] >= 0 for row in timings.values()))

    def test_offline_reference_receives_same_optional_sensor_capability(self):
        for enabled, expected_rays in ((True, 64), (False, 32)):
            with self.subTest(detail_scan=enabled):
                geometry = []

                class ReferenceStub:
                    def __init__(self, grid, start, goal, sensor_range, directions,
                                 robot_radius=0., safety_margin=.05):
                        geometry.append((sensor_range, np.asarray(directions).copy()))
                        self.robot_radius = robot_radius

                    def calculate(self, actual_length, grid, reached_goal, seconds):
                        return dict(status='reference_only', reference_path_length=100.,
                                    reference_coverage=1., actual_path_length=actual_length,
                                    actual_coverage=.5, comparable=False)

                env = self.room(allow_offline=True)
                with patch('coverage_benchmark.CoverageBenchmark', ReferenceStub), \
                        patch('coverage_benchmark.print_benchmark'):
                    self.simulate(env, max_steps=4, benchmark=True, detail_scan=enabled)
                self.assertEqual(len(geometry), 1)
                self.assertEqual(geometry[0][0], 12)
                self.assertEqual(geometry[0][1].shape, (expected_rays, 2))
                np.testing.assert_array_equal(geometry[0][1][:32], RaySensor(None).directions)
                # True map access occurs only once, after all online scans.
                self.assertEqual(env.map_reads, [len(env.rays)])


if __name__ == '__main__':
    unittest.main(verbosity=2)
