"""Verify an existing high-level run without changing its data or weights.

Run this helper with the WSL project's Python. Reports go into a new directory.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--skip-smoke", action="store_true")
    args = parser.parse_args()
    source, run = args.source.resolve(), args.run.resolve()
    require((source / "demo.py").is_file(), "Source must contain demo.py")
    require(run.is_dir(), "Experiment directory does not exist")
    output = run.parent / (
        "verification_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    )
    output.mkdir(exist_ok=False)
    report = dict(
        status="running",
        source=str(source),
        run=str(run),
        python=sys.executable,
        checks=[],
        smoke=[],
    )

    def passed(name, details):
        report["checks"].append(dict(name=name, details=details))
        print("PASS:", name, details, flush=True)

    try:
        manifest_path = run / "data/manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        training = json.loads(
            (run / "models/training_summary.json").read_text(encoding="utf-8")
        )
        evaluation = json.loads(
            (run / "evaluation/evaluation.json").read_text(encoding="utf-8")
        )
        manifest_hash = digest(manifest_path)
        require(not manifest["errors"], "Collection has recorded errors")
        require(
            training["manifest_sha256"]
            == evaluation["manifest_sha256"]
            == manifest_hash,
            "Manifest hash differs from training/evaluation provenance",
        )
        seeds = {k: set(manifest["seeds"][k]) for k in ("train", "validation", "test")}
        require(
            not (
                seeds["train"] & seeds["validation"]
                or seeds["train"] & seeds["test"]
                or seeds["validation"] & seeds["test"]
            ),
            "Map split leakage",
        )
        expected = {
            (split, seed, behavior)
            for split in ("train", "validation")
            for seed in seeds[split]
            for behavior in ("balanced", "gain")
        }
        actual = [(r["split"], r["seed"], r["behavior"]) for r in manifest["episodes"]]
        require(
            len(actual) == len(set(actual)) and set(actual) == expected,
            "Missing or duplicate collection episodes",
        )
        passed("manifest and splits", {k: len(v) for k, v in seeds.items()})

        for row in manifest["episodes"]:
            path = (run / "data" / row["path"]).resolve()
            require(
                path.is_relative_to(run / "data"), "Data path escapes run directory"
            )
            require(digest(path) == row["sha256"], "Data hash mismatch: " + str(path))
        passed("all collected file hashes", len(actual))

        source_changes = []
        expected_sources = dict(manifest["source_sha256"])
        expected_sources.update(
            {
                "offline_rl/" + k: v
                for k, v in training["config"]["source_sha256"].items()
            }
        )
        for name, expected_hash in expected_sources.items():
            path = source / name
            if not path.is_file() or digest(path) != expected_hash:
                source_changes.append(name)
        report["source_changes"] = source_changes
        require(
            not source_changes,
            "Source changed since experiment: " + ", ".join(source_changes),
        )
        passed("source matches original experiment", len(expected_sources))

        # Verify archived hashes BEFORE any model deserialization.
        for method in ("bc", "iql"):
            path = run / "models" / (method + "_final.pt")
            require(
                digest(path)
                == training["methods"][method]["sha256"]
                == evaluation["checkpoint_sha256"][method],
                method + " checkpoint hash mismatch",
            )
            passed(method + " checkpoint hash", path.stat().st_size)

        os.environ.setdefault("MPLBACKEND", "Agg")
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(source))
        import torch
        from offline_rl.highlevel_train import load_dataset
        from offline_rl.highlevel_adapter import HighLevelSelector, FEATURE_SPEC

        torch.set_num_threads(2)
        report["torch"] = torch.__version__
        data = load_dataset(manifest_path)
        audit = data["meta"]
        require(not audit["collection_errors"], "Data audit has collection errors")
        passed(
            "live dataset contract audit",
            {
                k: audit[k]
                for k in (
                    "episode_count",
                    "options_loaded",
                    "split_counts",
                    "map_counts",
                )
            },
        )

        observation = {k: data[k][0] for k in ("context", "candidates", "mask")}
        for method in ("bc", "iql"):
            path = run / "models" / (method + "_final.pt")
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)
            require(
                checkpoint["manifest_sha256"] == manifest_hash
                and checkpoint["feature_spec"] == FEATURE_SPEC
                and checkpoint["algorithm"] == method,
                "Checkpoint contract mismatch",
            )
            policy = HighLevelSelector.from_checkpoint(path)
            action = int(policy.agent.act(observation))
            require(
                0 <= action < len(observation["mask"]) and observation["mask"][action],
                "Model returned an invalid candidate",
            )
            passed(method + " loaded and inference valid", action)
        del data

        if not args.skip_smoke:
            from offline_rl.highlevel_collect import run_episode

            seed = min(
                seeds["test"], key=lambda s: (manifest["map_sizes"]["test"][str(s)], s)
            )
            size = manifest["map_sizes"]["test"][str(seed)]
            for method in ("bc", "iql"):
                print("RUN:", method, "map", seed, "size", size, flush=True)
                result = run_episode(
                    dict(
                        source=str(source),
                        out=str(output / "episodes"),
                        size=size,
                        seed=seed,
                        split="test",
                        name=method,
                        save_options=False,
                        checkpoint=str(run / "models" / (method + "_final.pt")),
                        max_steps=manifest["protocol"]["max_steps"],
                    )
                )
                report["smoke"].append(result)
                require(result["task_success_99"], method + " smoke task failed")
                require(
                    result["goal_distance"] <= manifest["protocol"]["goal_tolerance"],
                    method + " endpoint alignment failed",
                )
                passed(
                    method + " closed-loop smoke",
                    {
                        k: result[k]
                        for k in (
                            "seed",
                            "status",
                            "reachable_free_coverage",
                            "path_length",
                            "motion_rejections",
                        )
                    },
                )
        report["status"] = "passed"
    except Exception as exc:
        report["status"] = "failed"
        report["error"] = str(exc)
        report["traceback"] = traceback.format_exc()
        print(report["traceback"], flush=True)
    finally:
        destination = output / "verification.json"
        destination.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print("REPORT:", destination, flush=True)
    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    sys.exit(main())
