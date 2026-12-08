"""Train fixed-budget masked-viewpoint IQL / BC from trusted local NPZ episodes.

This is offline learning: collection and closed-loop evaluation are separate.
Test maps are integrity-checked, never used for updates or model selection.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .highlevel_adapter import FEATURE_SPEC
from .highlevel_model import BC, IQL

SPLITS = {"train": 0, "validation": 1, "test": 2}
ARRAY_KEYS = ("context", "candidates", "mask", "next_context", "next_candidates", "next_mask",
              "actions", "rewards", "raw_rewards", "discounts", "terminals", "duration",
              "step", "end_step", "stages")
TRAIN_KEYS = ("context", "candidates", "mask", "next_context", "next_candidates", "next_mask",
              "actions", "rewards", "discounts", "terminals")
DISCOUNT = .99


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def _integer_array(values, name):
    if not np.all(np.isfinite(values)) or not np.all(values == values.astype(np.int64)):
        raise ValueError(f"{name} must contain finite integers")
    return values.astype(np.int64)


def load_dataset(manifest_path):
    """Validate every episode then concatenate options, preserving failures.

    Only options with an observed next decision, or a true terminal endpoint,
    are accepted. Time-limit/censored final options must have been removed by
    the collector; earlier transitions from failed/timeout episodes are kept.
    """
    manifest_path = Path(manifest_path).resolve()
    raw_manifest = manifest_path.read_bytes()
    manifest = json.loads(raw_manifest.decode("utf-8-sig"))
    if manifest.get("schema_version") != 1 or manifest.get("kind") != "highlevel_viewpoint_options":
        raise ValueError("unsupported high-level dataset manifest")
    declared = manifest.get("seeds", {})
    declared_sets = {}
    seed_split = {}
    for split in SPLITS:
        if split not in declared:
            raise ValueError(f"manifest missing {split} map seeds")
        seeds = [int(x) for x in declared[split]]
        if len(seeds) != len(set(seeds)):
            raise ValueError(f"duplicate declared seeds in {split}")
        declared_sets[split] = set(seeds)
        for seed in seeds:
            if seed in seed_split:
                raise ValueError("map seed leakage across dataset splits")
            seed_split[seed] = split
    episodes = manifest.get("episodes", [])
    if not episodes:
        raise ValueError("no complete option episodes in manifest")
    combined = {key: [] for key in ARRAY_KEYS}
    combined.update(splits=[], map_seeds=[], episode_indices=[])
    seen_hashes, seen_paths, seen_ids = set(), set(), set()
    episode_audit = []
    c, k, f = (FEATURE_SPEC[name] for name in ("context_dim", "max_candidates", "candidate_dim"))
    for episode_index, entry in enumerate(episodes):
        split = entry.get("split")
        seed = int(entry["seed"])
        size = int(entry["size"])
        if split not in SPLITS or seed not in declared_sets[split]:
            raise ValueError("episode seed/split disagrees with manifest declarations")
        if size < 2:
            raise ValueError("invalid map size")
        episode_path = (manifest_path.parent / entry["path"]).resolve()
        if episode_path in seen_paths:
            raise ValueError("duplicate episode path")
        seen_paths.add(episode_path)
        actual_hash = hashlib.sha256(episode_path.read_bytes()).hexdigest()
        if actual_hash != entry.get("sha256"):
            raise ValueError("episode SHA256 mismatch")
        if actual_hash in seen_hashes:
            raise ValueError("duplicate episode content")
        seen_hashes.add(actual_hash)
        with np.load(episode_path, allow_pickle=False) as archive:
            missing = set(ARRAY_KEYS) - set(archive.files)
            if missing or "metadata_json" not in archive or "feature_spec_json" not in archive:
                raise ValueError(f"missing episode arrays: {sorted(missing)}")
            arrays = {key: np.array(archive[key], copy=True) for key in ARRAY_KEYS}
            metadata = json.loads(str(archive["metadata_json"].item()))
            feature_spec = json.loads(str(archive["feature_spec_json"].item()))
        if feature_spec != FEATURE_SPEC:
            raise ValueError("feature_spec differs from the current online encoder")
        model_metadata = metadata.get("model_metadata", {})
        if model_metadata.get("feature_spec") != FEATURE_SPEC:
            raise ValueError("episode model_metadata feature_spec mismatch")
        if not np.isclose(float(model_metadata.get("discount", np.nan)), DISCOUNT, rtol=0, atol=1e-12):
            raise ValueError("episode discount mismatch")
        if int(metadata.get("seed", -1)) != seed or int(metadata.get("size", -1)) != size:
            raise ValueError("episode identity mismatch")
        identity = (seed, size, str(entry.get("behavior", model_metadata.get("name", ""))))
        if identity in seen_ids:
            raise ValueError("duplicate map/behavior episode identity")
        seen_ids.add(identity)
        n = len(arrays["actions"])
        if n < 1 or n != int(metadata.get("retained_options", -1)):
            raise ValueError("empty episode or retained_options mismatch")
        shapes = {"context": (n, c), "next_context": (n, c),
                  "candidates": (n, k, f), "next_candidates": (n, k, f),
                  "mask": (n, k), "next_mask": (n, k)}
        for key, values in arrays.items():
            expected = shapes.get(key, (n,))
            if values.shape != expected:
                raise ValueError(f"{key} shape {values.shape} differs from {expected}")
            if values.dtype.kind not in "biuf" or not np.all(np.isfinite(values)):
                raise ValueError(f"{key} must be a finite numeric array")
        for key in ("mask", "next_mask", "terminals"):
            if not np.all((arrays[key] == 0) | (arrays[key] == 1)):
                raise ValueError(f"{key} must be boolean/binary")
            arrays[key] = arrays[key].astype(bool)
        for key in ("actions", "duration", "step", "end_step", "stages"):
            arrays[key] = _integer_array(arrays[key], key)
        if not arrays["mask"].any(1).all():
            raise ValueError("current options require nonempty candidate sets")
        actions = arrays["actions"]
        if np.any(actions < 0) or np.any(actions >= k) or not arrays["mask"][np.arange(n), actions].all():
            raise ValueError("recorded action selects an invalid or padded candidate")
        duration = arrays["duration"]
        if np.any(duration < 1) or not np.array_equal(arrays["end_step"] - arrays["step"], duration):
            raise ValueError("option duration must be positive and match motor step endpoints")
        if arrays["step"][0] < 0 or arrays["end_step"][-1] > int(metadata.get("motor_steps", -1)):
            raise ValueError("option endpoints outside the episode")
        if n > 1 and not np.array_equal(arrays["end_step"][:-1], arrays["step"][1:]):
            raise ValueError("option motor steps are not contiguous")
        if not np.allclose(arrays["discounts"], DISCOUNT ** duration, rtol=2e-6, atol=1e-8):
            raise ValueError("option discount must equal gamma ** duration")
        terminals = arrays["terminals"]
        if terminals[:-1].any() or bool(terminals[-1]) != bool(metadata.get("terminal", False)):
            raise ValueError("terminal labels disagree with episode termination")
        if bool(metadata.get("terminal")) and (bool(metadata.get("timeout")) or bool(metadata.get("truncated"))):
            raise ValueError("true terminal episode cannot also be censored")
        if np.any(arrays["next_mask"][terminals]):
            raise ValueError("true terminal next candidates must be empty")
        if not arrays["next_mask"][~terminals].any(1).all():
            raise ValueError("nonterminal option lacks observed next candidates (censored tail)")
        for key in ("context", "candidates", "mask"):
            if n > 1 and not np.allclose(arrays["next_" + key][:-1], arrays[key][1:], rtol=1e-6, atol=1e-7):
                raise ValueError(f"option observation continuity mismatch: {key}")
        if np.any((arrays["stages"] < 0) | (arrays["stages"] > 3)):
            raise ValueError("invalid stage labels")
        for key in ARRAY_KEYS:
            combined[key].append(arrays[key])
        combined["splits"].append(np.full(n, SPLITS[split], np.int64))
        combined["map_seeds"].append(np.full(n, seed, np.int64))
        combined["episode_indices"].append(np.full(n, episode_index, np.int64))
        episode_audit.append(dict(path=str(episode_path), sha256=actual_hash, seed=seed, size=size,
                                  split=split, behavior=identity[-1], options=n,
                                  status=metadata.get("status"), terminal=bool(metadata.get("terminal")),
                                  timeout=bool(metadata.get("timeout")), truncated=bool(metadata.get("truncated")),
                                  motor_steps=int(metadata["motor_steps"])))
    data = {key: np.concatenate(parts, axis=0) for key, parts in combined.items()}
    for key in ("context", "candidates", "next_context", "next_candidates", "rewards", "raw_rewards", "discounts"):
        data[key] = data[key].astype(np.float32)
    split_counts = {s: int(np.sum(data["splits"] == code)) for s, code in SPLITS.items()}
    actual_maps = {s: sorted(set(map(int, data["map_seeds"][data["splits"] == code]))) for s, code in SPLITS.items()}
    audit = dict(schema_version=1, kind=manifest["kind"], manifest_sha256=hashlib.sha256(raw_manifest).hexdigest(),
                 feature_spec=FEATURE_SPEC, discount=DISCOUNT, episode_count=len(episode_audit),
                 options_loaded=len(data["actions"]), split_counts=split_counts,
                 map_counts={s: len(v) for s, v in actual_maps.items()}, map_seeds=actual_maps,
                 declared_map_seeds={s: sorted(v) for s, v in declared_sets.items()},
                 stage_counts={str(i): int(np.sum(data["stages"] == i)) for i in range(4)},
                 terminal_options=int(data["terminals"].sum()),
                 failed_episodes_retained=sum(e["status"] != "goal_reached" for e in episode_audit),
                 collection_errors=manifest.get("errors", []),
                 duration=dict(min=int(data["duration"].min()), mean=float(data["duration"].mean()),
                               max=int(data["duration"].max())),
                 raw_reward=dict(mean=float(data["raw_rewards"].mean()), min=float(data["raw_rewards"].min()),
                                 max=float(data["raw_rewards"].max())), episodes=episode_audit)
    data["meta"] = audit
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--reward-scale", type=float, default=.05)
    parser.add_argument("--seed", type=int, default=20261018)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--log-every", type=int, default=500)
    args = parser.parse_args()
    if min(args.updates, args.batch_size, args.hidden_dim, args.threads, args.log_every) < 1:
        parser.error("counts must be positive")
    if not np.isfinite(args.reward_scale) or args.reward_scale <= 0:
        parser.error("reward scale must be finite and positive")
    data = load_dataset(args.manifest)
    audit = data.pop("meta")
    if audit['collection_errors'] or any(
            set(audit['map_seeds'][s]) != set(audit['declared_map_seeds'][s])
            for s in ('train', 'validation')):
        raise ValueError('Finish collecting all declared learning maps before training')
    indexes = {s: np.flatnonzero(data["splits"] == code) for s, code in SPLITS.items()}
    if any(len(indexes[s]) == 0 for s in ("train", "validation")):
        raise ValueError("training requires nonempty map-disjoint train / validation sets")
    if not audit["declared_map_seeds"]["test"]:
        raise ValueError("declare disjoint held-out test seeds for subsequent closed-loop evaluation")
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "dataset_audit.json", audit)
    print(json.dumps({k: audit[k] for k in ("episode_count", "options_loaded", "split_counts", "map_counts", "stage_counts")}), flush=True)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    tensors = {k: torch.from_numpy(data[k]) for k in TRAIN_KEYS}
    tensors["rewards"] = tensors["rewards"] * args.reward_scale

    def batch(indices):
        result = {key: values[indices] for key, values in tensors.items()}
        # Drop only all-padding suffixes; never reorder or remove valid actions.
        for prefix in ("", "next_"):
            occupied_columns = result[prefix + "mask"].any(0).nonzero().flatten()
            width = int(occupied_columns[-1]) + 1 if len(occupied_columns) else 1
            for name in ("candidates", "mask"):
                result[prefix + name] = result[prefix + name][:, :width]
        return result

    def diagnostics(agent, indices):
        totals = {}
        for offset in range(0, len(indices), 256):
            chosen = indices[offset:offset + 256]
            for key, value in agent.evaluate_batch(batch(chosen)).items():
                totals[key] = totals.get(key, 0.) + float(value) * len(chosen)
        return {key: value / len(indices) for key, value in totals.items()}

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    config.update(device="cpu", torch_version=str(torch.__version__), learning_rate=3e-4,
                  discount=DISCOUNT, expectile=.7, temperature=3., target_tau=.005,
                  reward_scale_basis="untuned engineering preset; applied only in learning",
                  checkpoint_selection="final fixed budget, no test-set selection",
                  source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in Path(__file__).parent.glob("highlevel_*.py")})
    save_json(args.out / "config.json", config)
    summary = dict(config=config, manifest_sha256=audit["manifest_sha256"], feature_spec=FEATURE_SPEC,
                   split_counts=audit["split_counts"], map_counts=audit["map_counts"], methods={})
    diagnostic_rng = np.random.default_rng(args.seed)
    train_diagnostic = diagnostic_rng.choice(indexes["train"], min(2048, len(indexes["train"])), replace=False)
    for name, learner in (("bc", BC), ("iql", IQL)):
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        agent = learner(FEATURE_SPEC["context_dim"], FEATURE_SPEC["candidate_dim"],
                        hidden_dim=args.hidden_dim, device="cpu")
        began = time.perf_counter()
        records = []
        with (args.out / f"{name}_training.jsonl").open("w", encoding="utf-8") as log:
            for update in range(args.updates + 1):
                if update:
                    chosen = rng.choice(indexes["train"], args.batch_size, replace=True)
                    agent.update(batch(chosen))
                if update % args.log_every == 0 or update == args.updates:
                    row = dict(algorithm=name, update=update, seconds=time.perf_counter()-began,
                               train=diagnostics(agent, train_diagnostic),
                               validation=diagnostics(agent, indexes["validation"]))
                    log.write(json.dumps(row, allow_nan=False) + "\n")
                    log.flush()
                    records.append(row)
                    print(json.dumps(row, allow_nan=False), flush=True)
        checkpoint = dict(schema_version=1, algorithm=name, model=agent.state_dict(),
                          feature_spec=FEATURE_SPEC, discount=DISCOUNT,
                          manifest_sha256=audit["manifest_sha256"], training_config=config)
        checkpoint_path = args.out / f"{name}_final.pt"
        torch.save(checkpoint, checkpoint_path)
        summary["methods"][name] = dict(checkpoint=str(checkpoint_path),
            sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(), updates=agent.updates,
            seconds=time.perf_counter()-began, initial=records[0], final=records[-1], model_config=agent.config)
        save_json(args.out / "training_summary.json", summary)
    print("Offline high-level training complete; held-out navigation evaluation remains required.", flush=True)


if __name__ == "__main__":
    main()
