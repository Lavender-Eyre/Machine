from pathlib import Path
import sys, os, json, subprocess, csv
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))
os.chdir(root)
for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"
import run_generalization_v1 as v

out = root / "runs/ablation_three_seeds"
out.mkdir(parents=True, exist_ok=True)
old = root / "runs/hierarchical_20261017"
seeds = [20261019, 20261020]
arms = ["full", "unit"]
archive = [root / "runs/generalization_v1", root / "runs/generalization_g3"]


def maps():
    return [
        (d, row)
        for d in archive
        for row in v.read(d / "suite.json")["maps"]
        if row["group"] != "reproduction"
    ]


def run_arm(seed, arm):
    import torch
    import numpy as np
    from offline_rl import highlevel_train as train

    base = out / str(seed) / arm
    base.mkdir(parents=True, exist_ok=True)
    models = base / "models"
    if not (models / "training_summary.json").exists():
        if arm == "unit":
            train.IQL._weights = lambda self, advantage: torch.ones_like(advantage)
        sys.argv = [
            "highlevel_train",
            "--manifest",
            str(old / "data/manifest.json"),
            "--out",
            str(models),
            "--updates",
            "4000",
            "--batch-size",
            "64",
            "--hidden-dim",
            "64",
            "--reward-scale",
            ".05",
            "--seed",
            str(seed),
            "--threads",
            "2",
        ]
        train.main()
    s = v.read(models / "training_summary.json")
    assert (
        s["methods"]["iql"]["updates"] == 4000
        and s["config"]["seed"] == seed
        and s["split_counts"]["test"] == 0
    )
    ck = models / "iql_final.pt"
    h = v.sha(ck)
    assert h == s["methods"]["iql"]["sha256"]
    if arm == "unit":

        def actor(name):
            return torch.load(models / name, map_location="cpu", weights_only=False)[
                "model"
            ]["actor"]

        a, b = actor("bc_final.pt"), actor("iql_final.pt")
        assert all(torch.equal(a[k], b[k]) for k in a)
    target = base / "evaluation.json"
    state = (
        v.read(target)
        if target.exists()
        else dict(episodes=[], errors=[], status="running")
    )
    completed = {r["map_id"] for r in state["episodes"]}
    for d, row in maps():
        if row["id"] in completed:
            continue
        r = v.evaluate_one(
            str(root), str(base), str(base), row | {"file": str(d / row["file"])}, "iql"
        )
        r.update(training_seed=seed, arm=arm, checkpoint_sha256=h)
        state["episodes"].append(r)
        v.save(target, state)
        print(
            "DONE",
            seed,
            arm,
            len(state["episodes"]),
            row["id"],
            r["status"],
            flush=True,
        )
    assert len(state["episodes"]) == 90
    state["status"] = "complete"
    v.save(target, state)


def orchestrate():
    v.setup(root)
    prior = v.read(archive[0] / "provenance.json")
    for k, h in prior["sources"].items():
        assert v.sha(root / k) == h, k
    audit = v.read(root / "runs/ablation_unit_weight_20261018/ablation_audit.json")
    assert audit["unit_actor_equals_archived_bc"] and audit[
        "source_checkpoint"
    ] == v.sha(old / "models/bc_final.pt")
    specs = maps()
    assert len({r["id"] for _, r in specs}) == len(specs) == 90
    for d, r in specs:
        assert v.sha(d / r["file"]) == r["sha256"]
    v.save(
        out / "protocol.json",
        dict(
            new_training_seeds=seeds,
            original_seed=20261018,
            arms=arms,
            updates=4000,
            train_manifest=v.sha(old / "data/manifest.json"),
            maps=[r for _, r in specs],
            runner_sha256=v.sha(__file__),
            note="One serial evaluator per seed/arm. Timing is not compared. Unit IQL overrides only actor sample weights with ones.",
        ),
    )

    def launch(job):
        seed, arm = job
        with (out / f"{seed}_{arm}.log").open("a") as log:
            subprocess.run(
                [sys.executable, "-u", __file__, str(seed), arm],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(launch, [(s, a) for s in seeds for a in arms]))


def report():
    import numpy as np

    data = defaultdict(dict)
    for d in archive:
        for r in v.read(d / "evaluation.json")["episodes"]:
            if r["group"] != "reproduction" and r["behavior"] in ("iql", "bc"):
                data[20261018, r["map_id"]][
                    "full" if r["behavior"] == "iql" else "unit"
                ] = r
    for seed in seeds:
        for arm in arms:
            e = v.read(out / str(seed) / arm / "evaluation.json")
            assert e["status"] == "complete" and not e["errors"]
            for r in e["episodes"]:
                key = (seed, r["map_id"])
                assert arm not in data[key]
                data[key][arm] = r
    assert len(data) == 270
    rows = []
    for (seed, mid), p in sorted(data.items()):
        a, b = p["full"], p["unit"]
        assert all(
            a[k] == b[k] == data[20261018, mid]["full"][k]
            for k in ["map_sha256", "start", "goal", "max_steps"]
        )
        both = a["task_success_99"] and b["task_success_99"]
        ratio = a["path_length"] / b["path_length"] if both else None
        rows.append(
            dict(
                seed=seed,
                map_id=mid,
                group=a["group"],
                size=a["size"],
                full_success=a["task_success_99"],
                unit_success=b["task_success_99"],
                full_status=a["status"],
                unit_status=b["status"],
                full_length=a["path_length"],
                unit_length=b["path_length"],
                ratio=ratio,
            )
        )

    def write(name, rs):
        with (out / name).open("w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=rs[0])
            w.writeheader()
            w.writerows(rs)

    write("paired_maps.csv", rows)

    def summarize(rs):
        vals = [r["ratio"] for r in rs if r["ratio"] is not None]
        return dict(
            maps=len(rs),
            full_success=sum(r["full_success"] for r in rs),
            unit_success=sum(r["unit_success"] for r in rs),
            pairs=len(vals),
            shorter=sum(x < 1 - 1e-9 for x in vals),
            ties=sum(abs(x - 1) <= 1e-9 for x in vals),
            mean_ratio=float(np.mean(vals)),
            median_ratio=float(np.median(vals)),
        )

    totals = [
        dict(seed=s, **summarize([r for r in rows if r["seed"] == s]))
        for s in [20261018, *seeds]
    ]
    write("by_seed.csv", totals)
    groups = sorted({(r["group"], r["size"]) for r in rows})
    sub = [
        dict(
            seed=s,
            group=g,
            size=z,
            **summarize(
                [r for r in rows if (r["seed"], r["group"], r["size"]) == (s, g, z)]
            ),
        )
        for s in [20261018, *seeds]
        for g, z in groups
    ]
    write("by_seed_and_group.csv", sub)
    print(json.dumps(totals), flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_arm(int(sys.argv[1]), sys.argv[2])
    else:
        orchestrate()
        report()
