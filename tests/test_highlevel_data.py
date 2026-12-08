"""Integrity tests for variable-duration viewpoint options and map splits."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from offline_rl.highlevel_adapter import FEATURE_SPEC
from offline_rl.highlevel_train import load_dataset


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.manifest = dict(schema_version=1, kind="highlevel_viewpoint_options",
                             seeds={"train": [100], "validation": [200], "test": [300]}, errors=[], episodes=[])
        self.arrays = {}
        self.metadata = {}
        for split, seed in (("train", 100), ("validation", 200)):
            n, k, c, f = 2, 32, 22, 16
            obs = np.zeros((n, c), np.float32)
            obs[:, 0] = [.2, .3]
            obs[:, 1] = seed / 1000
            candidates = np.zeros((n, k, f), np.float32)
            candidates[:, :2, 0] = [[1, 2], [3, 4]]
            mask = np.zeros((n, k), bool)
            mask[:, :2] = True
            nxt = np.concatenate((obs[1:], np.zeros((1, c), np.float32)))
            nxt_c = np.concatenate((candidates[1:], np.zeros((1, k, f), np.float32)))
            nxt_m = np.concatenate((mask[1:], np.zeros((1, k), bool)))
            arrays = dict(context=obs, candidates=candidates, mask=mask,
                          next_context=nxt, next_candidates=nxt_c, next_mask=nxt_m,
                          actions=np.array([0, 1]), rewards=np.array([2., 3.]), raw_rewards=np.array([2.1, 3.1]),
                          discounts=.99 ** np.array([3, 5]), terminals=np.array([False, True]),
                          duration=np.array([3, 5]), step=np.array([0, 3]), end_step=np.array([3, 8]), stages=np.array([0, 1]))
            meta = dict(size=40 if split == "train" else 80, seed=seed, status="goal_reached", terminal=True,
                        timeout=False, truncated=False, motor_steps=8, retained_options=2,
                        model_metadata=dict(name="balanced", discount=.99, feature_spec=FEATURE_SPEC))
            self.arrays[split], self.metadata[split] = arrays, meta
            self.manifest["episodes"].append(dict(path=f"{split}.npz", seed=seed, size=meta["size"],
                                                 split=split, behavior="balanced"))
        self.write()

    def tearDown(self):
        self.temp.cleanup()

    def write(self):
        for entry in self.manifest["episodes"]:
            split = entry["split"]
            path = self.root / entry["path"]
            np.savez_compressed(path, **self.arrays[split], metadata_json=json.dumps(self.metadata[split]),
                                feature_spec_json=json.dumps(FEATURE_SPEC))
            entry["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        (self.root / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def load(self):
        return load_dataset(self.root / "manifest.json")

    def test_valid_mixed_map_sizes_and_no_test_trajectories(self):
        data = self.load()
        self.assertEqual(data["context"].shape, (4, 22))
        self.assertEqual(data["meta"]["split_counts"], {"train": 2, "validation": 2, "test": 0})
        self.assertEqual(data["meta"]["declared_map_seeds"]["test"], [300])
        self.assertEqual(data["meta"]["terminal_options"], 2)

    def test_map_seed_leakage_rejected(self):
        self.manifest["seeds"]["test"].append(100)
        self.write()
        with self.assertRaisesRegex(ValueError, "leakage"):
            self.load()

    def test_episode_hash_mismatch_rejected(self):
        path = self.root / "train.npz"
        path.write_bytes(path.read_bytes() + b"corrupt")
        with self.assertRaisesRegex(ValueError, "SHA256"):
            self.load()

    def test_padding_action_rejected(self):
        self.arrays["train"]["actions"][0] = 2
        self.write()
        with self.assertRaisesRegex(ValueError, "padded"):
            self.load()

    def test_bad_duration_discount_rejected(self):
        self.arrays["train"]["discounts"][0] = .99
        self.write()
        with self.assertRaisesRegex(ValueError, "gamma"):
            self.load()

    def test_empty_nonterminal_next_mask_rejected(self):
        self.arrays["train"]["next_mask"][0] = False
        self.write()
        with self.assertRaisesRegex(ValueError, "censored"):
            self.load()

    def test_terminal_next_mask_must_be_empty(self):
        self.arrays["train"]["next_mask"][-1, 0] = True
        self.write()
        with self.assertRaisesRegex(ValueError, "terminal next"):
            self.load()

    def test_failed_timeout_earlier_options_are_retained(self):
        self.metadata["train"].update(status="max_steps", terminal=False, timeout=True, truncated=True)
        self.arrays["train"]["terminals"][-1] = False
        self.arrays["train"]["next_mask"][-1, 0] = True
        self.write()
        data = self.load()
        self.assertEqual(data["meta"]["failed_episodes_retained"], 1)
        self.assertEqual(data["meta"]["options_loaded"], 4)

    def test_observation_continuity_rejected(self):
        self.arrays["train"]["next_context"][0, 3] = .5
        self.write()
        with self.assertRaisesRegex(ValueError, "continuity"):
            self.load()

    def test_nonfinite_feature_rejected(self):
        self.arrays["train"]["context"][0, 0] = np.nan
        self.write()
        with self.assertRaisesRegex(ValueError, "finite"):
            self.load()

    def test_feature_schema_mismatch_rejected(self):
        self.metadata["train"]["model_metadata"]["feature_spec"] = {"version": 2}
        self.write()
        with self.assertRaisesRegex(ValueError, "feature_spec"):
            self.load()


if __name__ == "__main__":
    unittest.main()
