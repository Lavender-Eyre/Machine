"""Recompute path savings from the archived trajectories, without PyTorch."""

from collections import defaultdict
from pathlib import Path
from statistics import mean
import csv
import hashlib
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
REC = ROOT / "records"
RUN = ROOT / "runs"


def read(path):
    return json.loads(path.read_bytes())


def verify(ok, description):
    if not ok:
        raise ValueError(description)


def checked(path, expected):
    verify(hashlib.sha256(path.read_bytes()).hexdigest() == expected, path)
    return path


def trajectory(folder, row, maps):
    mid = row["map_id"]
    verify(row["map_sha256"] == maps[mid], mid)
    name = next(key for key in row["files"] if key.endswith(".trajectory.npz"))
    with np.load(checked(folder / name, row["files"][name])) as data:
        path = data["path_lengths"]
        coverage = data["reachable_free_coverage"]
        verify(len(path) == len(coverage) == row["steps"] + 1, name)
        verify(math.isclose(path[-1], row["path_length"], rel_tol=1e-6), name)
        verify(
            row["task_success_99"]
            == bool(row["goal_reached"] and coverage[-1] >= 0.99),
            name,
        )
        ix = np.flatnonzero(coverage >= 0.90)
        return float(path[-1]), float(path[ix[0]]) if len(ix) else None


def check_pairs(name, pairs, count):
    verify(len(pairs) == count, name)
    with (ROOT / "results/ablation" / (name + "_pairs.csv")).open(
        encoding="utf-8-sig"
    ) as f:
        rows = list(csv.DictReader(f))
    verify(len(rows) == count, name)
    savings, early, total = [], [], []
    for row in rows:
        p = pairs.pop((int(row["seed"]), row["map_id"]))
        full, unit = p["full"], p["unit"]
        for arm in ("full", "unit"):
            for field, val in zip(("length", "early"), p[arm]):
                verify(
                    math.isclose(float(row[arm + "_" + field]), val, rel_tol=1e-6),
                    row["map_id"],
                )
        savings.append(1 - full[0] / unit[0])
        early.append(unit[1] - full[1])
        total.append(unit[0] - full[0])
    print(
        f"{name}: {count} pairs, {sum(s>1e-9 for s in savings)} shorter, "
        f"mean saving {mean(savings):.2%}, {mean(total):.2f} cells, early share {sum(early)/sum(total):.2%}"
    )


def main():
    hold = REC / "ablation_holdout30"
    multi = REC / "ablation_three_seeds"
    base = RUN / "hierarchical_20261017"
    audit = read(RUN / "ablation_unit_weight_20261018/ablation_audit.json")
    verify(audit["unit_actor_equals_archived_bc"], "BC equivalence")
    checked(base / "models/bc_final.pt", audit["source_checkpoint"])
    maps, counts = {}, defaultdict(int)
    original, independent = defaultdict(dict), defaultdict(dict)
    for folder in [REC / "generalization_v1", REC / "generalization_g3", hold]:
        for m in read(folder / "suite.json")["maps"]:
            checked(folder / m["file"], m["sha256"])
            maps[m["id"]] = m["sha256"]
        if folder == hold:
            continue
        for row in read(folder / "evaluation.json")["episodes"]:
            values = trajectory(folder, row, maps)
            if row["group"] == "reproduction":
                continue
            key = row["behavior"]
            counts[key] += int(row["task_success_99"])
            if key in ("bc", "iql"):
                original[20261018, row["map_id"]][
                    "full" if key == "iql" else "unit"
                ] = values
    print("90 maps:", dict(counts))
    verify(counts == dict(iql=90, bc=90, balanced=90, random=70), "success totals")
    for key, digest in read(hold / "protocol.json")["checkpoint_sha256"].items():
        seed, arm = key.split("/")
        if seed == "20261018":
            model = (
                base / "models"
                if arm == "full"
                else RUN / "ablation_unit_weight_20261018"
            )
        else:
            d = multi / key
            model = d / "models"
            for row in read(d / "evaluation.json")["episodes"]:
                verify(
                    row["task_success_99"] and row["checkpoint_sha256"] == digest, key
                )
                original[int(seed), row["map_id"]][arm] = trajectory(d, row, maps)
        checked(model / "iql_final.pt", digest)
        d = hold / "episodes_by_model" / key
        for f in d.glob("*.json"):
            row = read(f)
            verify(row["task_success_99"] and row["checkpoint_sha256"] == digest, key)
            independent[int(seed), row["map_id"]][arm] = trajectory(d, row, maps)
    check_pairs("original90", original, 270)
    check_pairs("holdout30", independent, 90)


if __name__ == "__main__":
    main()
