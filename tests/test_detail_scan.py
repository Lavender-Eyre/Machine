"""Dense scans add only local raycast evidence and never alter normal geometry."""
import unittest

import numpy as np

from sensor import RaySensor


class RaycastOnlyEnvironment:
    """A sensor-facing simulator API with a one-cell slit in a vertical wall."""
    def __init__(self):
        self.calls = []
        self.close_slit = False

    @property
    def map(self):
        raise AssertionError('The sensor may not inspect the full map')

    def raycast(self, origin, direction, max_range):
        origin, direction = np.asarray(origin), np.asarray(direction)
        self.calls.append((origin.copy(), direction.copy(), max_range))
        observations, visited = [], set()
        for distance in np.arange(.1, max_range+.05, .1):
            x, y = np.rint(origin+distance*direction).astype(int)
            if (x, y) in visited:
                continue
            visited.add((x, y))
            blocked = not (0 <= x <= 30 and 0 <= y <= 30) or (
                x == 20 and (y != 11 or self.close_slit))
            observations.append((int(x), int(y), int(blocked)))
            if blocked:
                break
        return observations


class LegacyRaySensor:
    """Frozen pre-detail behavior, used only for exact compatibility assertions."""
    def __init__(self, env, range=12, num_rays=32):
        self.env = env
        self.range = int(range)
        angles = np.linspace(0, 2*np.pi, int(num_rays), endpoint=False)
        self.directions = [(float(np.cos(a)), float(np.sin(a))) for a in angles]
        self.previous = {}
        self.changed_cells = set()

    def scan(self, pos):
        pos = np.asarray(pos, dtype=float)
        x, y = np.rint(pos).astype(int)
        observations = [(int(x), int(y), 0)]
        for direction in self.directions:
            observations.extend(self.env.raycast(pos, direction, self.range))
        merged = {}
        for x, y, value in observations:
            key = (int(x), int(y))
            merged[key] = max(merged.get(key, 0), int(value))
        current = dict(merged)
        self.changed_cells = {cell for cell, value in current.items()
                              if cell in self.previous and self.previous[cell] != value}
        self.previous = current
        return [(x, y, value) for (x, y), value in current.items()]


class DetailScanTests(unittest.TestCase):
    def test_normal_scan_matches_legacy_order_values_changes_and_rays_exactly(self):
        actual_env, expected_env = RaycastOnlyEnvironment(), RaycastOnlyEnvironment()
        actual, expected = RaySensor(actual_env), LegacyRaySensor(expected_env)
        for pos, blocked in (([10., 10.], False), ([10.3, 11.], False),
                             ([10.3, 11.], True), ([10.3, 11.], False)):
            actual_env.close_slit = expected_env.close_slit = blocked
            self.assertEqual(actual.scan(pos), expected.scan(pos))
            self.assertEqual(actual.previous, expected.previous)
            self.assertEqual(actual.changed_cells, expected.changed_cells)
            self.assertEqual(actual.last_ray_count, 32)
            self.assertEqual(actual.last_extra_cells, set())
        self.assertEqual(len(actual_env.calls), len(expected_env.calls))
        for first, second in zip(actual_env.calls, expected_env.calls):
            np.testing.assert_array_equal(first[0], second[0])
            np.testing.assert_array_equal(first[1], second[1])
            self.assertEqual(first[2], second[2])

    def test_detail_rays_see_slit_without_seeing_through_adjacent_wall(self):
        env = RaycastOnlyEnvironment()
        sensor = RaySensor(env)
        normal = {(x, y): value for x, y, value in sensor.scan([10., 10.])}
        detailed = {(x, y): value for x, y, value in sensor.scan([10., 10.], detail=True)}
        self.assertNotIn((21, 11), normal)
        self.assertEqual(detailed[(21, 11)], 0)
        self.assertEqual(detailed[(20, 10)], 1)
        self.assertNotIn((21, 10), detailed)
        self.assertEqual(sensor.last_extra_cells, set(detailed)-set(normal))
        self.assertIn((21, 11), sensor.last_extra_cells)
        self.assertEqual(sensor.last_ray_count, 64)
        self.assertTrue(all(distance == 12 for _, _, distance in env.calls))

    def test_detail_does_not_change_planner_directions_or_later_normal_scans(self):
        env = RaycastOnlyEnvironment()
        sensor = RaySensor(env)
        directions = sensor.directions
        expected_directions = np.array(directions)
        first = sensor.scan([10., 10.])
        sensor.scan([10., 10.], detail=True)
        self.assertIs(sensor.directions, directions)
        np.testing.assert_array_equal(sensor.directions, expected_directions)
        self.assertEqual(sensor.num_rays, 32)
        self.assertEqual(sensor.range, 12)
        self.assertIsInstance(sensor.detail_directions, tuple)
        self.assertEqual(len(sensor.detail_directions), 64)
        np.testing.assert_array_equal(sensor.detail_directions[:32], expected_directions)
        np.testing.assert_array_equal(sensor.detail_directions[32:],
                                      [ray[1] for ray in env.calls[-32:]])
        extra_angles = np.mod(np.arctan2(
            [ray[1][1] for ray in env.calls[-32:]],
            [ray[1][0] for ray in env.calls[-32:]]), 2*np.pi)
        np.testing.assert_allclose(extra_angles,
                                   np.linspace(0., 2*np.pi, 32, endpoint=False)+np.pi/32)
        self.assertEqual(sensor.scan([10., 10.]), first)
        self.assertEqual(sensor.last_ray_count, 32)
        self.assertFalse(sensor.last_extra_cells)

    def test_detail_preserves_change_detection_and_deduplicates_observations(self):
        env = RaycastOnlyEnvironment()
        sensor = RaySensor(env)
        observations = sensor.scan([10., 10.], detail=True)
        self.assertEqual(len(observations), len({(x, y) for x, y, _ in observations}))
        self.assertFalse(sensor.changed_cells)
        env.close_slit = True
        blocked = {(x, y): value for x, y, value in sensor.scan([10., 10.], detail=True)}
        self.assertEqual(blocked[(20, 11)], 1)
        self.assertIn((20, 11), sensor.changed_cells)
        self.assertNotIn((21, 11), blocked)
        # Unobserved space behind a newly closed wall is not invented as free.
        self.assertNotIn((21, 11), sensor.last_extra_cells)
        sensor.scan([10., 10.], detail=True)
        self.assertFalse(sensor.changed_cells)

    def test_details_respect_custom_ray_count_and_range(self):
        env = RaycastOnlyEnvironment()
        sensor = RaySensor(env, range=5, num_rays=8)
        sensor.scan([10., 10.], detail=True)
        self.assertEqual(sensor.last_ray_count, 16)
        self.assertEqual(len(env.calls), 16)
        self.assertTrue(all(distance == 5 for _, _, distance in env.calls))
        self.assertEqual(len(sensor.directions), 8)


if __name__ == '__main__':
    unittest.main(verbosity=2)
