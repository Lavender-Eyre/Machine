"""Evaluate fixed checkpoints on held-out maps, without heuristic movement."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

from .iql import IQL, BC
from .train import save_json
from .data import context_spec


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--max-steps', type=int, default=3000)
    parser.add_argument('--split', choices=['validation', 'test'], default='test')
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error('max-steps must be positive')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    if manifest.get('detail_scan') is not False or manifest.get('sensor_protocol') != 'range12_rays32_every_step_no_detail':
        raise ValueError('Checkpoint evaluator requires the fixed 32-ray data protocol')
    for name, digest in manifest['source_sha256'].items():
        if hashlib.sha256((args.source / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f'Collector/evaluator source mismatch: {name}')
    # Bind environment modules to the precise collector version.
    sys.path.insert(0, str(args.source.resolve()))
    from .evaluate import evaluate_policy
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    seeds = manifest['seeds'][args.split]
    train_seeds = set(manifest['seeds']['train'])
    if train_seeds.intersection(seeds):
        raise ValueError('Held-out map leakage')
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    result = dict(kind='initial_offline_policy_closed_loop_pilot', split=args.split,
                  seeds=seeds, size=manifest['size'], max_steps=args.max_steps,
                  manifest_sha256=manifest_hash, methods={},
                  limitations=[
                      'One training seed; small map sample; no statistical performance claim.',
                      'No heuristic motion fallback. Collision guard only rejects proposed actions.',
                      'Goal tolerance 0.1 cells and periodic task audits differ from collector controller.',
                      'Failure/timeout paths must not be interpreted as efficient successful routes.',
                      'Only current observations and causal history summaries enter the policy.',
                      'Ground-truth free coverage is evaluator-only, computed after each episode.'])
    for name, cls in (('bc', BC), ('iql', IQL)):
        path = args.models / f'{name}_final.pt'
        # Only load our own trusted local checkpoint files.
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        if (checkpoint.get('schema_version') != 1 or checkpoint['algorithm'] != name
                or checkpoint['manifest_sha256'] != manifest_hash
                or checkpoint['encoding'] != context_spec(manifest['size'])):
            raise ValueError(f'Checkpoint/data contract mismatch: {name}')
        agent = cls(**checkpoint['model']['config'], device='cpu')
        agent.load_state_dict(checkpoint['model'])
        rows = evaluate_policy(agent, seeds, size=manifest['size'], max_steps=args.max_steps,
            policy_name=name, trajectory_dir=args.out / 'trajectories', verbose=True)
        keys = ('steps', 'reachable_free_coverage', 'known_grid_coverage', 'path_length',
                'goal_distance', 'raw_return', 'motion_rejection_rate', 'seconds')
        aggregate = {f'mean_{key}': float(np.mean([row[key] for row in rows])) for key in keys}
        aggregate.update(episodes=len(rows), goal_reached=sum(r['goal_reached'] for r in rows),
                         task_success_95=sum(r['task_success_95'] for r in rows))
        result['methods'][name] = dict(checkpoint=str(path),
            checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            aggregate=aggregate, episodes=rows)
        save_json(args.out / 'evaluation.json', result)
        print(json.dumps(dict(algorithm=name, **aggregate), allow_nan=False), flush=True)
    print(f'Saved held-out results: {args.out / "evaluation.json"}', flush=True)


if __name__ == '__main__':
    main()
