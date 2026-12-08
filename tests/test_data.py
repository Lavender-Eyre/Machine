"""Causal feature, dataset-leakage and Bellman-ending contracts."""
import copy
import json
from pathlib import Path
import pickle
import tempfile
import unittest

import numpy as np

from offline_rl.data import context_spec, encode_observation, load_dataset, split_for_seed


class OfflineDataTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parent)
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.size = 5
        self.seed = next(seed for seed in range(100) if split_for_seed(seed) == "train")

    def state(self, x, y=1, stage=0):
        grid = np.zeros((self.size, self.size), np.float32)
        grid[0, :] = grid[-1, :] = grid[:, 0] = grid[:, -1] = 1
        return np.concatenate(([x, y, 1, stage, 1, 3, 3, 0, 1, 1, 1], grid.ravel())).astype(np.float32)

    def episode(self, name="episode", status="goal_reached", seed=None, path_points=(1, 2, 3)):
        seed = self.seed if seed is None else seed
        timeout = status in ("step_limit", "return_step_limit")
        interrupted = status in ("window_closed", "cancelled")
        metadata = dict(schema_version=2, episode_id=name, map_seed=seed,
            behavior_policy="tour", split=split_for_seed(seed),
            config=dict(size=self.size, goal=[3, 1], start=[path_points[0], 1]),
            status=status, terminal=not (timeout or interrupted), timeout=timeout,
            truncated=timeout or interrupted, transitions=len(path_points)-1,
            failure_reason=None if status == "goal_reached" else status)
        rows = []
        for i, (x, nx) in enumerate(zip(path_points, path_points[1:])):
            ending = i == len(path_points)-2
            rows.append(dict(state=self.state(x), next_state=self.state(nx),
                action=np.array([nx-x, 0], np.float32), reward=1., stage=0,
                episode_id=name, map_seed=seed, behavior_policy="tour", split=split_for_seed(seed),
                timestep=i, mode="explore", next_mode="explore", motion_rejected=False,
                terminal=metadata["terminal"] and ending, timeout=timeout and ending,
                truncated=metadata["truncated"] and ending))
        entry = dict(path=f"{name}.pkl", seed=seed, policy="tour", split=split_for_seed(seed))
        self.write_episode(entry, metadata, rows)
        return entry, metadata, rows

    def write_episode(self, entry, metadata, rows):
        path = self.root / entry["path"]
        path.write_bytes(pickle.dumps(rows))
        path.with_suffix(".metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    def manifest(self, entries):
        path = self.root / "manifest.json"
        path.write_text(json.dumps(dict(schema_version=1, size=self.size, episodes=entries)), encoding="utf-8")
        return path

    def feature(self, name):
        item = next(item for item in context_spec(self.size)["layout"] if item["name"] == name)
        return slice(item["offset"], item["offset"] + item["length"])

    def test_goal_context_and_full_resolution_map(self):
        visits = np.zeros((self.size, self.size), np.float32)
        a = encode_observation(self.state(1), self.size, [3, 1], [1, 1], "explore", [0, 0], visits)
        b = encode_observation(self.state(1), self.size, [3, 3], [1, 1], "explore", [0, 0], visits)
        self.assertEqual(a.dtype, np.float32)
        self.assertEqual(len(a), 2*self.size*self.size+28)
        np.testing.assert_array_equal(a[self.feature("belief_grid")], self.state(1)[11:])
        self.assertFalse(np.array_equal(a, b))
        np.testing.assert_allclose(a[self.feature("goal_xy")], [.75, .25])
        np.testing.assert_allclose(a[self.feature("goal_relative_xy")], [.5, 0])

    def test_history_is_causal_without_future_visit_leakage(self):
        entry, _, _ = self.episode()
        data = load_dataset(self.manifest([entry]))
        before = data["observations"][0, self.feature("visit_counts")].reshape(self.size, self.size)
        after = data["next_observations"][0, self.feature("visit_counts")].reshape(self.size, self.size)
        last = data["next_observations"][1, self.feature("visit_counts")].reshape(self.size, self.size)
        self.assertEqual(before[1, 1], .5)
        self.assertEqual(before[1, 2], 0)
        self.assertEqual(before[1, 3], 0)
        self.assertEqual(after[1, 2], .5)
        self.assertEqual(after[1, 3], 0)
        self.assertEqual(last[1, 3], .5)
        np.testing.assert_array_equal(data["observations"][0, self.feature("previous_action")], [0, 0])
        np.testing.assert_array_equal(data["next_observations"][0, self.feature("previous_action")], [1, 0])
        np.testing.assert_array_equal(data["next_observations"][0], data["observations"][1])

    def test_terminal_truncation_and_failures_are_preserved(self):
        for status, terminal, timeout, truncated in (
                ("goal_reached", True, False, False),
                ("no_progress", True, False, False),
                ("returned_to_start", True, False, False),
                ("step_limit", False, True, True),
                ("window_closed", False, False, True)):
            with self.subTest(status=status):
                entry, _, _ = self.episode(name=status, status=status)
                data = load_dataset(self.manifest([entry]))
                self.assertEqual(len(data["actions"]), 2)
                self.assertEqual(bool(data["terminals"][-1]), terminal)
                self.assertEqual(bool(data["timeouts"][-1]), timeout)
                self.assertEqual(bool(data["truncated"][-1]), truncated)
                self.assertFalse(data["terminals"][0])

    def test_map_cross_split_leakage_rejected_before_loading(self):
        entry, _, _ = self.episode()
        conflicting = {**entry, "split": "test", "path": "different.pkl"}
        with self.assertRaisesRegex(ValueError, "map split leakage"):
            load_dataset(self.manifest([entry, conflicting]))

    def test_seed_split_and_sidecar_must_agree(self):
        entry, metadata, rows = self.episode()
        with self.assertRaisesRegex(ValueError, "split_for_seed"):
            load_dataset(self.manifest([{**entry, "split": "test"}]))
        metadata["split"] = "test"
        self.write_episode(entry, metadata, rows)
        with self.assertRaisesRegex(ValueError, "metadata split disagrees"):
            load_dataset(self.manifest([entry]))

    def test_duplicate_path_id_and_relabelled_trajectory_are_rejected(self):
        entry, metadata, rows = self.episode()
        with self.assertRaisesRegex(ValueError, "duplicate episode path"):
            load_dataset(self.manifest([entry, entry]))
        other = {**entry, "path": "copy.pkl"}
        self.write_episode(other, metadata, rows)
        with self.assertRaisesRegex(ValueError, "duplicate episode_id"):
            load_dataset(self.manifest([entry, other]))
        metadata, rows = copy.deepcopy(metadata), copy.deepcopy(rows)
        metadata["episode_id"] = "relabeled"
        for row in rows:
            row["episode_id"] = "relabeled"
            row["stage"] = 1
            row["state"][3] = row["next_state"][3] = 1
        self.write_episode(other, metadata, rows)
        with self.assertRaisesRegex(ValueError, "duplicate trajectory content"):
            load_dataset(self.manifest([entry, other]))

    def test_action_delta_mismatch_is_rejected(self):
        entry, metadata, rows = self.episode()
        rows[0]["action"][:] = 0
        self.write_episode(entry, metadata, rows)
        with self.assertRaisesRegex(ValueError, "position delta"):
            load_dataset(self.manifest([entry]))

    def test_rejected_motion_counted_but_not_learned_history_retained(self):
        entry, metadata, rows = self.episode(path_points=(1, 1, 2))
        rows[0]["motion_rejected"] = True
        rows[0]["reward"] = -1
        self.write_episode(entry, metadata, rows)
        data = load_dataset(self.manifest([entry]))
        self.assertEqual(data["meta"]["records_seen"], 2)
        self.assertEqual(data["meta"]["samples_loaded"], 1)
        self.assertEqual(data["meta"]["rejected_motion_dropped"], 1)
        self.assertEqual(data["timesteps"].tolist(), [1])
        visits = data["observations"][0, self.feature("visit_counts")].reshape(self.size, self.size)
        self.assertEqual(float(visits[1, 1]), .5)
        np.testing.assert_array_equal(data["observations"][0, self.feature("previous_action")], [0, 0])

    def test_inconsistent_ending_and_nonfinite_state_rejected(self):
        entry, metadata, rows = self.episode()
        rows[0]["terminal"] = True
        self.write_episode(entry, metadata, rows)
        with self.assertRaisesRegex(ValueError, "flags inconsistent"):
            load_dataset(self.manifest([entry]))
        rows[0]["terminal"] = False
        rows[0]["state"][0] = float("nan")
        self.write_episode(entry, metadata, rows)
        with self.assertRaisesRegex(ValueError, "finite shape"):
            load_dataset(self.manifest([entry]))

    def test_required_next_mode_and_map_schema(self):
        entry, metadata, rows = self.episode()
        del rows[0]["next_mode"]
        self.write_episode(entry, metadata, rows)
        with self.assertRaisesRegex(ValueError, "mode and next_mode"):
            load_dataset(self.manifest([entry]))
        rows[0]["next_mode"] = "explore"
        rows[0]["state"][11] = 2
        self.write_episode(entry, metadata, rows)
        with self.assertRaisesRegex(ValueError, "three-valued"):
            load_dataset(self.manifest([entry]))


if __name__ == "__main__":
    unittest.main()
