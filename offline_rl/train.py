"""Fixed-budget offline IQL and BC pilot. Test maps never select checkpoints."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import numpy as np
import torch

from .data import load_dataset, SPLITS
from .iql import IQL, BC


def save_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--updates', type=int, default=4000)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--hidden-dim', type=int, default=128)
    parser.add_argument('--seed', type=int, default=20261017)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--reward-scale', type=float, default=0.1)
    parser.add_argument('--log-every', type=int, default=250)
    args = parser.parse_args()
    if min(args.updates, args.batch_size, args.hidden_dim, args.threads, args.log_every) < 1:
        parser.error('All counts must be positive')
    if not np.isfinite(args.reward_scale) or args.reward_scale <= 0:
        parser.error('Reward scale must be finite and positive')
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    data = load_dataset(args.manifest)
    metadata = data.pop('meta')
    save_json(args.out / 'dataset_audit.json', metadata)
    print(json.dumps({k: metadata[k] for k in ('episode_count', 'samples_loaded', 'split_counts', 'stage_counts', 'feature_dim')}), flush=True)
    indexes = {split: np.flatnonzero(data['splits'] == code) for split, code in SPLITS.items()}
    if any(len(indexes[s]) == 0 for s in ('train', 'validation', 'test')):
        raise ValueError('Pilot requires nonempty disjoint train, validation, test maps')
    keys = ('observations', 'actions', 'rewards', 'next_observations', 'terminals')
    tensors = {key: torch.as_tensor(data[key], dtype=torch.float32) for key in keys}
    # Fixed engineering scale, never fitted using validation or test statistics.
    tensors['rewards'] = tensors['rewards'] * args.reward_scale

    def batch(indices):
        return {key: tensor[indices] for key, tensor in tensors.items()}

    def diagnostics(agent, indices):
        totals = {}
        for offset in range(0, len(indices), 256):
            chosen = indices[offset:offset + 256]
            metrics = agent.evaluate_batch(batch(chosen))
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value) * len(chosen)
        return {key: value / len(indices) for key, value in totals.items()}

    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(device='cpu', torch_version=str(torch.__version__), learning_rate=3e-4,
                  checkpoint_selection='final fixed budget; no test selection',
                  source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in Path(__file__).parent.glob('*.py')})
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    config['collector_source_sha256'] = manifest['source_sha256']
    save_json(args.out / 'config.json', config)
    summary = dict(config=config, manifest_sha256=metadata['manifest_sha256'],
                   split_counts=metadata['split_counts'], stage_counts=metadata['stage_counts'], methods={})
    diagnostic_rng = np.random.default_rng(args.seed)
    train_diag = diagnostic_rng.choice(indexes['train'], min(1024, len(indexes['train'])), replace=False)
    for name, cls in (('bc', BC), ('iql', IQL)):
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        rng = np.random.default_rng(args.seed)
        agent = cls(metadata['feature_dim'], hidden_dim=args.hidden_dim, device='cpu')
        began = time.perf_counter()
        records = []
        with (args.out / f'{name}_training.jsonl').open('w', encoding='utf-8') as log:
            for update in range(args.updates + 1):
                if update:
                    idx = rng.choice(indexes['train'], args.batch_size, replace=True)
                    agent.update(batch(idx))
                if update % args.log_every == 0 or update == args.updates:
                    row = dict(algorithm=name, update=update, seconds=time.perf_counter()-began,
                               train=diagnostics(agent, train_diag),
                               validation=diagnostics(agent, indexes['validation']))
                    log.write(json.dumps(row, allow_nan=False) + '\n')
                    log.flush()
                    records.append(row)
                    print(json.dumps(row, allow_nan=False), flush=True)
        checkpoint = dict(schema_version=1, algorithm=name, model=agent.state_dict(),
                          encoding=metadata['context_spec'], size=metadata['size'],
                          manifest_sha256=metadata['manifest_sha256'], training_config=config)
        checkpoint_path = args.out / f'{name}_final.pt'
        torch.save(checkpoint, checkpoint_path)
        summary['methods'][name] = dict(checkpoint=str(checkpoint_path),
             sha256=hashlib.sha256(checkpoint_path.read_bytes()).hexdigest(),
             updates=agent.updates, seconds=time.perf_counter()-began,
             initial=records[0], final=records[-1], model_config=agent.config)
        save_json(args.out / 'training_summary.json', summary)
    print('Offline training complete. Run held-out closed-loop evaluation before drawing conclusions.', flush=True)


if __name__ == '__main__':
    main()
