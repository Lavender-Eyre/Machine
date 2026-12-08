"""Collect every episode of a map-disjoint, multi-policy offline learning pilot."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import contextlib
import hashlib
import json
from pathlib import Path
import sys
import time


def write_json(path, payload):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)


def choose_seeds(source, counts, start):
    sys.path.insert(0, str(source))
    from dataset import split_for_seed
    chosen = {name: [] for name in counts}
    seed = start
    while any(len(chosen[k]) < counts[k] for k in counts):
        split = split_for_seed(seed)
        if len(chosen[split]) < counts[split]:
            chosen[split].append(seed)
        seed += 1
    return chosen


def collect_one(job):
    import numpy as np
    from scipy.ndimage import label
    source, out, size, budget, seed, split, policy = job
    sys.path.insert(0, str(source))
    import demo
    out = Path(out)
    tag = f'{split}_{seed}_{policy}'
    path = out / f'{tag}.pkl'
    captured, original = [], demo.Maze2D

    def capture(*args, **kwargs):
        env = original(*args, **kwargs)
        captured.append(env)
        return env

    demo.Maze2D = capture
    began = time.perf_counter()
    try:
        with (out / f'{tag}.log').open('w', buffering=1) as log, contextlib.redirect_stdout(log):
            status, coverage, data = demo.run(
                size=size, seed=seed, max_steps=budget, render=False,
                manual_goal=False, benchmark=False, exploration_policy=policy,
                detail_scan=False, output=str(path))
    finally:
        demo.Maze2D = original
    if not data.data:
        raise RuntimeError(f'Empty episode: {tag}')
    # Evaluator only: the true grid never enters the saved learning observations.
    env = captured[-1]
    components, _ = label(env.map == 0)
    sx, sy = np.rint(env.start).astype(int)
    reachable = (components == components[sy, sx]) & (components != 0)
    final = data.data[-1]['next_state'][-size * size:].reshape(size, size)
    summary = dict(status=status, steps=len(data.data), known_coverage=float(coverage),
                   reachable_free_coverage=float(np.mean(final[reachable] != -1)),
                   path_length=data.metrics['total_path_length'],
                   motion_rejections=data.metrics.get('motion_rejections', 0),
                   raw_return=float(sum(t['reward'] for t in data.data)),
                   seconds=time.perf_counter() - began)
    return dict(path=path.name, metadata_path=path.with_suffix('.metadata.json').name,
                seed=seed, split=split, policy=policy,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(), **summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--size', type=int, default=40)
    parser.add_argument('--train-maps', type=int, default=10)
    parser.add_argument('--validation-maps', type=int, default=3)
    parser.add_argument('--test-maps', type=int, default=3)
    parser.add_argument('--seed-start', type=int, default=1000)
    parser.add_argument('--policies', nargs='+', choices=['nearest', 'gain', 'balanced', 'tour'],
                        default=['tour', 'balanced'])
    parser.add_argument('--max-steps', type=int, default=3000)
    parser.add_argument('--workers', type=int, default=2)
    args = parser.parse_args()
    if min(args.train_maps, args.validation_maps, args.test_maps, args.max_steps, args.workers) < 1:
        parser.error('Counts, budget and workers must be positive')
    if len(set(args.policies)) != len(args.policies):
        parser.error('Behavior policies must be unique')
    source, out = args.source.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    counts = dict(train=args.train_maps, validation=args.validation_maps, test=args.test_maps)
    seeds = choose_seeds(source, counts, args.seed_start)
    files = ['demo.py', 'dataset.py', 'state.py', 'maze_env.py', 'frontier.py',
             'comparison_policy.py', 'exploration_tour.py', 'astar.py', 'sensor.py',
             'mapping.py', 'stage.py', 'topology_graph.py']
    manifest = dict(schema_version=1, purpose='offline_rl_pilot_not_final_benchmark',
                    size=args.size, seeds=seeds, policies=args.policies,
                    max_steps=args.max_steps, detail_scan=False,
                    sensor_protocol='range12_rays32_every_step_no_detail',
                    source_sha256={f: hashlib.sha256((source/f).read_bytes()).hexdigest() for f in files},
                    episodes=[], errors=[])
    write_json(out/'manifest.json', manifest)
    jobs = [(str(source), str(out), args.size, args.max_steps, seed, split, policy)
            for split, group in seeds.items() for seed in group for policy in args.policies]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(collect_one, job): job for job in jobs}
        for future in as_completed(pending):
            job = pending[future]
            try:
                record = future.result()
                manifest['episodes'].append(record)
                print(json.dumps(record), flush=True)
            except Exception as exc:
                error = dict(seed=job[4], split=job[5], policy=job[6], error=repr(exc))
                manifest['errors'].append(error)
                print(json.dumps(error), flush=True)
            manifest['episodes'].sort(key=lambda r: (r['split'], r['seed'], r['policy']))
            write_json(out/'manifest.json', manifest)
    print(f"Collected {len(manifest['episodes'])}/{len(jobs)} episodes", flush=True)
    if manifest['errors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
