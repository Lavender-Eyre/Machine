"""Collect map-disjoint viewpoint-option data with the shared safe executor."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

from .highlevel_adapter import HighLevelSelector, FEATURE_SPEC

SOURCE_FILES = ['demo.py', 'comparison_policy.py', 'frontier.py', 'astar.py',
    'sensor.py', 'mapping.py', 'stage.py', 'topology_graph.py', 'maze_env.py',
    'robot.py', 'dataset.py', 'offline_rl/highlevel_adapter.py']


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temporary.replace(path)


def run_episode(job):
    """One process owns its environment; ground truth is evaluator-only."""
    source = Path(job['source'])
    sys.path.insert(0, str(source))
    import demo
    from .evaluate import _reachable_free_for_scoring
    out = Path(job['out'])
    out.mkdir(parents=True, exist_ok=True)
    name = job.get('name', job.get('behavior', 'model'))
    prefix = f"{job['split']}_{job['size']}_{job['seed']}_{name}"
    if job.get('checkpoint'):
        import torch
        torch.set_num_threads(1)
        policy = HighLevelSelector.from_checkpoint(job['checkpoint'])
    else:
        policy = HighLevelSelector(behavior=job['behavior'], epsilon=job.get('epsilon', 0.),
                                   seed=job['seed']+593, discount=.99)
    captured = []
    factory = demo.Maze2D
    def capture(*args, **kwargs):
        env = factory(*args, **kwargs)
        captured.append(env)
        return env
    demo.Maze2D = capture
    began = perf_counter()
    try:
        with (out/f'{prefix}.log').open('w', encoding='utf-8') as log, redirect_stdout(log):
            status, coverage, dataset = demo.run(size=job['size'], seed=job['seed'],
                max_steps=job.get('max_steps', 5000), render=False, manual_goal=False,
                output=None, benchmark=False, detail_scan=False,
                exploration_policy='balanced', decision_policy=policy,
                complete_coverage=True, residual_cell_limit=0)
    finally:
        demo.Maze2D = factory
    env = captured[0]
    reachable = _reachable_free_for_scoring(env.map, env.start)
    if not dataset.data:
        raise ValueError('No motor transitions were generated')
    grids = np.stack([dataset.data[0]['state'][11:].reshape(job['size'],job['size'])]+
                     [row['next_state'][11:].reshape(job['size'],job['size']) for row in dataset.data])
    free_curve = np.mean(grids[:, reachable] != -1, axis=1)
    positions = np.asarray([env.start]+[row['next_state'][:2] for row in dataset.data])
    path_lengths = np.concatenate(([0.], np.cumsum(np.linalg.norm(np.diff(positions.astype(float), axis=0), axis=1))))
    final_grid = grids[-1].astype(np.int8)
    del grids
    achieved90 = np.flatnonzero(free_curve >= .9)
    summary = dict(seed=job['seed'], size=job['size'], split=job['split'], behavior=name,
        status=status, goal_reached=status=='goal_reached',
        task_success_95=bool(status=='goal_reached' and free_curve[-1] >= .95),
        task_success_99=bool(status=='goal_reached' and free_curve[-1] >= .99),
        reachable_free_coverage=float(free_curve[-1]), known_grid_coverage=float(coverage),
        path_length=float(path_lengths[-1]), path_to_90_free_coverage=float(path_lengths[achieved90[0]]) if len(achieved90) else None,
        goal_distance=float(np.linalg.norm(positions[-1]-env.goal)), steps=len(dataset.data),
        decisions=len(policy.events), options=len(policy.rows),
        motion_rejections=int(dataset.metrics['motion_rejections']),
        raw_return=float(sum(row['reward'] for row in dataset.data)), seconds=perf_counter()-began,
        stage_counts={str(s):sum(row['stage']==s for row in dataset.data) for s in range(4)},
        epsilon=job.get('epsilon',0.), goal_tolerance=1e-5,
        complete_coverage=True, residual_cell_limit=0, detail_scan=False,
        start=env.start.tolist(), goal=env.goal.tolist(),
        heuristic_choice_fallback=False, execution='AStar known-free swept-footprint safe routes',
        selection_counts=dataset.metrics.get('selection_diagnostics', {}))
    if job.get('save_options', True):
        path = out/f'{prefix}.npz'
        policy.save(path)
        summary.update(path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    np.savez_compressed(out/f'{prefix}.trajectory.npz', positions=positions,
        path_lengths=path_lengths, reachable_free_coverage=free_curve, final_belief=final_grid,
        stages=np.asarray([r['stage'] for r in dataset.data]),
        targets=np.asarray([e['position'] for e in policy.events]),
        target_steps=np.asarray([e['step'] for e in policy.events]),
        start=env.start, goal=env.goal, metrics_json=json.dumps(summary))
    write_json(out/f'{prefix}.metrics.json', summary)
    return summary


def choose_seeds(source, counts, seed_start):
    sys.path.insert(0, str(source))
    from dataset import split_for_seed
    result = {split: [] for split in counts}
    seed = seed_start
    while any(len(result[k]) < counts[k] for k in result):
        split = split_for_seed(seed)
        if split in result and len(result[split]) < counts[split]:
            result[split].append(seed)
        seed += 1
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--train-maps', type=int, default=80)
    parser.add_argument('--validation-maps', type=int, default=10)
    parser.add_argument('--test-maps', type=int, default=15)
    parser.add_argument('--sizes', type=int, nargs='+', default=[40,60,80])
    parser.add_argument('--seed-start', type=int, default=20000)
    parser.add_argument('--max-steps', type=int, default=5000)
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--resume', action='store_true', help='Resume identical collection; keep completed episodes')
    args = parser.parse_args()
    if min(args.train_maps,args.validation_maps,args.test_maps,args.workers,args.max_steps) < 1 or min(args.sizes)<20:
        parser.error('Positive counts and map sizes>=20 required')
    out, source = args.out.resolve(), args.source.resolve()
    out.mkdir(parents=True, exist_ok=args.resume)
    seeds = choose_seeds(source, dict(train=args.train_maps,validation=args.validation_maps,test=args.test_maps), args.seed_start)
    map_sizes = {split:{str(seed):args.sizes[i%len(args.sizes)] for i,seed in enumerate(values)}
                 for split,values in seeds.items()}
    manifest = dict(schema_version=1,kind='highlevel_viewpoint_options',discount=.99,
        feature_spec=FEATURE_SPEC,seeds=seeds,map_sizes=map_sizes,
        source_sha256={name:hashlib.sha256((source/name).read_bytes()).hexdigest() for name in SOURCE_FILES},
        protocol=dict(sensor_range=12,sensor_rays=32,detail_scan=False,complete_coverage=True,
            residual_cell_limit=0,goal_tolerance=1e-5,max_steps=args.max_steps,
            candidate_shortlist=FEATURE_SPEC['shortlist'],test_used_for_training=False),
        episodes=[],errors=[])
    if args.resume:
        previous = json.loads((out/'manifest.json').read_text(encoding='utf-8'))
        for key in ('kind','discount','feature_spec','seeds','map_sizes','source_sha256','protocol'):
            if previous[key] != manifest[key]:
                raise ValueError(f'Cannot resume changed collection contract: {key}')
        for row in previous['episodes']:
            if hashlib.sha256((out/row['path']).read_bytes()).hexdigest() != row['sha256']:
                raise ValueError('Completed episode hash changed')
        manifest = previous
    write_json(out/'manifest.json',manifest)
    completed = {(r['split'],r['seed'],r['behavior']) for r in manifest['episodes']}
    jobs = []
    for split in ('train','validation'):
        for seed in seeds[split]:
            for behavior,epsilon in (('balanced',.15),('gain',.15)):
                if (split,seed,behavior) in completed:
                    continue
                jobs.append(dict(source=str(source),out=str(out),size=map_sizes[split][str(seed)],
                    seed=seed,split=split,behavior=behavior,epsilon=epsilon,max_steps=args.max_steps))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(run_episode,job):job for job in jobs}
        for future in as_completed(futures):
            job=futures[future]
            try:
                record=future.result()
                manifest['episodes'].append(record)
                print(json.dumps({k:record[k] for k in ('split','seed','size','behavior','status','options','steps','reachable_free_coverage','seconds')}),flush=True)
            except Exception as exc:
                error=dict(seed=job['seed'],size=job['size'],split=job['split'],behavior=job['behavior'],error=repr(exc))
                manifest['errors'].append(error)
                print(json.dumps(error),flush=True)
            manifest['episodes'].sort(key=lambda r:(r['split'],r['seed'],r['behavior']))
            write_json(out/'manifest.json',manifest)
    print(f"Collected {len(manifest['episodes'])}/{len(completed)+len(jobs)} high-level episodes",flush=True)
    if manifest['errors']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
