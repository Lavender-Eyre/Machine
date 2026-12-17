import importlib.util
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "generalization_runner", ROOT / "run_generalization_v1.py"
)
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
runner.setup(ROOT)


class GeneralizationTests(unittest.TestCase):
    def test_suite_separates_new_seeds_and_geometry(self):
        manifest = dict(
            seeds=dict(train=[20000], validation=[20009], test=[20003]),
            map_sizes=dict(
                train={"20000": 40}, validation={"20009": 40}, test={"20003": 40}
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "maps").mkdir()
            suite = runner.build_suite(out, manifest, 1)
            self.assertEqual(len(suite["maps"]), 7)
            self.assertEqual(len({r["geometry_sha256"] for r in suite["maps"]}), 7)
            for row in suite["maps"]:
                if row["group"] != "reproduction":
                    self.assertGreater(row["seed"], 30000)
                self.assertEqual(
                    row["max_steps"], 10000 if row["size"] == 100 else 5000
                )
                self.assertEqual(runner.sha(out / row["file"]), row["sha256"])

    def test_frozen_map_preserves_baseline_rollout_and_source(self):
        from offline_rl.highlevel_collect import run_episode
        import demo

        original_factory = demo.Maze2D
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / "maps").mkdir()
            env = runner.make_env(40, 20003)
            row = runner.freeze_map(out, "reproduction", 20003, env, 5000)
            expected = run_episode(
                dict(
                    source=str(ROOT),
                    out=str(out / "original"),
                    size=40,
                    seed=20003,
                    split="test",
                    name="balanced",
                    behavior="balanced",
                    epsilon=0.0,
                    max_steps=5000,
                    save_options=False,
                )
            )
            actual = runner.evaluate_one(str(ROOT), str(out), str(out), row, "balanced")
            self.assertIs(demo.Maze2D, original_factory)
            for key in ("status", "steps", "start", "goal", "reachable_free_coverage"):
                self.assertEqual(expected[key], actual[key], key)
            self.assertAlmostEqual(
                expected["path_length"], actual["path_length"], places=6
            )
            self.assertTrue(actual["task_success_99"])
            runner.save(out / "suite.json", {"maps": [row]})
            runner.write_report(out, dict(status="test", episodes=[actual], errors=[]))
            for name in (
                "REPORT.md",
                "summary.csv",
                "success_rates.png",
                "paired_path_ratios.png",
                "trajectory_reproduction_40_20003.png",
            ):
                self.assertGreater((out / name).stat().st_size, 0)
            with (out / row["file"]).open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "Frozen map changed"):
                runner.evaluate_one(str(ROOT), str(out), str(out), row, "balanced")

    def test_pairing_excludes_failed_and_unmatched_maps(self):
        rows = []
        for method, identity, success, length in [
            ("balanced", "a", True, 100),
            ("iql", "a", True, 80),
            ("balanced", "b", True, 100),
            ("iql", "b", False, 1),
            ("iql", "c", True, 5),
        ]:
            rows.append(
                dict(
                    group="G1",
                    size=40,
                    behavior=method,
                    map_id=identity,
                    task_success_99=success,
                    reachable_free_coverage=1.0 if success else 0.1,
                    path_length=length,
                    path_to_90_free_coverage=length if success else None,
                    motion_rejections=0,
                    status="goal_reached" if success else "step_limit",
                )
            )
        result = next(r for r in runner.summarize(rows) if r["method"] == "iql")
        self.assertEqual(result["episodes"], 3)
        self.assertEqual(result["success"], 2)
        self.assertEqual(result["paired_maps"], 1)
        self.assertAlmostEqual(result["paired_mean_path_ratio"], 0.8)


if __name__ == "__main__":
    unittest.main()
