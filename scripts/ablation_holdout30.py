import os, sys, csv, json, ast, shutil, itertools
from pathlib import Path
from types import SimpleNamespace
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, as_completed

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "1"
import numpy as np

root = Path(__file__).resolve().parents[1]
out = root / "runs/ablation_holdout30"
out.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(root))
import run_generalization_v1 as v

v.setup(root)
old = root / "runs/hierarchical_20261017"
multi = root / "runs/ablation_three_seeds"
hist = [root / "runs/generalization_v1", root / "runs/generalization_g3"]
seeds = (20261018, 20261019, 20261020)
arms = ("full", "unit")


def csvout(name, rows):
    with (out / name).open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def phase(d, r):
    k = next(k for k in r["files"] if k.endswith(".trajectory.npz"))
    assert v.sha(d / k) == r["files"][k]
    with np.load(d / k) as f:
        p, c = f["path_lengths"], f["reachable_free_coverage"]
        assert len(p) == len(c) == r["steps"] + 1 and np.isclose(
            p[-1], r["path_length"]
        )
        assert bool(r["task_success_99"]) == bool(r["goal_reached"] and c[-1] >= 0.99)
        idx = np.flatnonzero(c >= 0.9)
        early = float(p[idx[0]]) if len(idx) else None
        assert (early is None and r["path_to_90_free_coverage"] is None) or np.isclose(
            early, r["path_to_90_free_coverage"]
        )
        return [early, None if early is None else float(p[-1] - early)]


def combine(records, name, expected):
    groups = defaultdict(list)
    detail = []
    for (s, mid), p in sorted(records.items()):
        a, b = (p[k] for k in arms)
        x, y = a[0], b[0]
        assert all(x[k] == y[k] for k in ("map_sha256", "start", "goal", "max_steps"))
        both = x["task_success_99"] and y["task_success_99"]
        r = dict(
            seed=s,
            map_id=mid,
            group=x["group"],
            size=x["size"],
            full_success=x["task_success_99"],
            unit_success=y["task_success_99"],
            full_status=x["status"],
            unit_status=y["status"],
            full_length=x["path_length"],
            unit_length=y["path_length"],
            full_early=a[1][0],
            unit_early=b[1][0],
            full_late=a[1][1],
            unit_late=b[1][1],
            ratio=x["path_length"] / y["path_length"] if both else None,
        )
        detail.append(r)
        for key in [(s, x["group"], x["size"]), (s, "ALL", 0)]:
            groups[key].append(r)
    assert len(detail) == expected and all(
        len({r["seed"] for r in detail if r["map_id"] == mid}) == 3
        for _, mid in records
    )
    csvout(name + "_pairs.csv", detail)
    sums = []
    for (s, g, z), rs in sorted(groups.items()):
        paired = [r for r in rs if r["ratio"] is not None]
        row = dict(
            seed=s,
            group=g,
            size=z,
            maps=len(rs),
            full_success=sum(r["full_success"] for r in rs),
            unit_success=sum(r["unit_success"] for r in rs),
            pairs=len(paired),
            wins=sum(r["ratio"] < 1 - 1e-9 for r in paired),
        )
        for k in ("full_early", "unit_early", "full_late", "unit_late", "ratio"):
            row[k] = np.mean([r[k] for r in paired]) if paired else None
        if paired:
            row.update(
                delta_early=row["full_early"] - row["unit_early"],
                delta_late=row["full_late"] - row["unit_late"],
                saving_pct=100 * (1 - row["ratio"]),
            )
        sums.append(row)
    csvout(name + "_summary.csv", sums)


def archive():
    records = defaultdict(dict)
    for s in seeds:
        for arm in arms:
            ds = hist if s == seeds[0] else [multi / str(s) / arm]
            for d in ds:
                state = v.read(d / "evaluation.json")
                assert state["status"] == "complete" and not state["errors"]
                for r in state["episodes"]:
                    if r["group"] == "reproduction" or (
                        s == seeds[0]
                        and r["behavior"] != ("bc" if arm == "unit" else "iql")
                    ):
                        continue
                    records[s, r["map_id"]][arm] = (r, phase(d, r))
    combine(records, "original90", 270)


def model(s, arm):
    if s == seeds[0]:
        return (
            old / "models/iql_final.pt"
            if arm == "full"
            else root / "runs/ablation_unit_weight_20261018/iql_final.pt"
        )
    return multi / str(s) / arm / "models/iql_final.pt"


def freeze():
    prov, manifest, _ = v.provenance(root, old)
    for k, h in v.read(hist[1] / "provenance.json")["sources"].items():
        assert v.sha(root / k) == h, k
    configs = [
        ("original100", 100, 51001, 10000),
        ("loops60", 60, 52001, 5000),
        ("original50", 50, 53001, 5000),
    ]
    hashes = {}
    for s, arm in itertools.product(seeds, arms):
        path = model(s, arm)
        h = v.sha(path)
        expected = (
            (
                prov["checkpoints"]["iql"]
                if arm == "full"
                else v.read(
                    root / "runs/ablation_unit_weight_20261018/ablation_audit.json"
                )["unit_checkpoint"]
            )
            if s == seeds[0]
            else v.read(path.parent / "training_summary.json")["methods"]["iql"][
                "sha256"
            ]
        )
        assert h == expected
        # Let the unchanged evaluator resolve its normal checkpoint name.
        m = out / "weights" / str(s) / arm / "models"
        m.mkdir(parents=True, exist_ok=True)
        if not (m / "iql_final.pt").exists():
            (m / "iql_final.pt").symlink_to(path)
        hashes[f"{s}/{arm}"] = h
    v.save(
        out / "protocol.json",
        dict(
            configs=configs,
            training_seeds=seeds,
            checkpoint_sha256=hashes,
            runner_sha256=v.sha(__file__),
            generator_sha256=v.sha(root / "run_generalization_g3.py"),
            settings=v.read(hist[0] / "suite.json")["protocol"],
            selection="First ten unique geometrically valid maps from each seed start, increment by one; no policy filtering",
            primary="task_success_99 for all episodes, mean per-map full/unit path ratio on joint successes; group and seed separately",
            stage="cut at first reachable free coverage >= 0.90; full minus unit distance on joint successes",
        ),
    )
    seen = set()
    used = set()
    for d in hist:
        for r in v.read(d / "suite.json")["maps"]:
            seen.add(r["geometry_sha256"])
            used.add(r["seed"])
    for split, ss in manifest["seeds"].items():
        for i in ss:
            seen.add(
                v.geometry_hash(v.make_env(manifest["map_sizes"][split][str(i)], i).map)
            )
            used.add(i)
    # Load only the archived generator definition, avoiding its experiment entry point.
    f = root / "run_generalization_g3.py"
    fn = next(
        n
        for n in ast.parse(f.read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == "generate"
    )
    ns = dict(np=np, SimpleNamespace=SimpleNamespace, deque=deque)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(f), "exec"), ns)
    (out / "maps").mkdir(exist_ok=True)
    rows = []
    rejected = []
    for g, z, start, budget in configs:
        i = start
        while sum(r["group"] == g for r in rows) < 10:
            assert i < start + 1000
            seed = i
            i += 1
            if seed in used:
                rejected.append([g, seed, "seed overlap"])
                continue
            env = (
                ns["generate"]("loops", seed) if g == "loops60" else v.make_env(z, seed)
            )
            h = v.geometry_hash(env.map)
            if h in seen:
                rejected.append([g, seed, "duplicate geometry"])
                continue
            try:
                r = v.freeze_map(out, g, seed, env, budget)
            except ValueError as e:
                rejected.append([g, seed, str(e)])
                continue
            seen.add(h)
            used.add(seed)
            rows.append(r)
    v.save(
        out / "suite.json",
        dict(
            maps=rows, rejected=rejected, protocol_sha256=v.sha(out / "protocol.json")
        ),
    )


def one(job):
    s, arm, row = job
    d = out / "episodes_by_model" / str(s) / arm
    target = d / (row["id"] + ".json")
    if target.exists():
        return
    weights = out / "weights" / str(s) / arm
    h = v.sha(weights / "models/iql_final.pt")
    assert h == v.read(out / "protocol.json")["checkpoint_sha256"][f"{s}/{arm}"]
    r = v.evaluate_one(
        str(root), str(weights), str(d), row | dict(file=str(out / row["file"])), "iql"
    )
    r.update(training_seed=s, arm=arm, checkpoint_sha256=h)
    v.save(target, r)


def main():
    archive()
    if not (out / "suite.json").exists():
        freeze()
    rows = v.read(out / "suite.json")["maps"]
    assert len(rows) == 30
    jobs = [(s, a, r) for r in rows for s in seeds for a in arms]
    with ProcessPoolExecutor(max_workers=4) as pool:
        fs = {pool.submit(one, j): j for j in jobs}
        for n, f in enumerate(as_completed(fs), 1):
            f.result()
            if n % 6 == 0:
                print("DONE", n, "/ 180", flush=True)
    pairs = defaultdict(dict)
    for s, a, row in jobs:
        d = out / "episodes_by_model" / str(s) / a
        r = v.read(d / (row["id"] + ".json"))
        assert (r["map_sha256"], r["training_seed"], r["arm"]) == (row["sha256"], s, a)
        pairs[s, row["id"]][a] = r, phase(d, r)
    combine(pairs, "holdout30", 90)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
