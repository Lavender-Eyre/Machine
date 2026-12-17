"""Run two frozen selectors on the same archived maze and verify both routes."""

import argparse
import math
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import run_generalization_v1 as runner


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("map_id", nargs="?", default="G3_loops_60_40011")
    args = parser.parse_args()
    model_dir = ROOT / "runs/hierarchical_20261017"
    runner.setup(ROOT)
    runner.provenance(ROOT, model_dir)
    for suite in ("generalization_g3", "generalization_v1"):
        folder = ROOT / "records" / suite
        if not (folder / "suite.json").is_file():
            continue
        maps = runner.read(folder / "suite.json")["maps"]
        row = next((m for m in maps if m["id"] == args.map_id), None)
        if row is not None:
            break
    else:
        parser.error("Map not found. Restore generalization.zip and check the map ID.")
    prior = runner.read(folder / "evaluation.json")["episodes"]
    models = ("bc", "iql")
    dest = ROOT / "outputs"
    dest.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix=args.map_id + "_", dir=dest))
    print(run)
    for model in models:
        result = runner.evaluate_one(
            str(ROOT),
            str(model_dir),
            str(run),
            dict(row, file=str(folder / row["file"])),
            model,
        )
        runner.save(run / (model + ".json"), result)
        old = next(
            r for r in prior if r["map_id"] == args.map_id and r["behavior"] == model
        )
        print(model, result["status"], result["path_length"])
        for key in ("task_success_99", "path_length", "reachable_free_coverage"):
            if not math.isclose(result[key], old[key], abs_tol=1e-5):
                raise ValueError(f"{model}: {key} differs from archived run")


if __name__ == "__main__":
    main()
