"""Paired, seed-reproducible exploration evaluation; truth is read AFTER runs."""
import argparse
import contextlib
import inspect
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.ndimage import label
from scipy.stats import t


def summarize(rows):
    groups = {}
    for size in sorted({row['size'] for row in rows}):
        policies = sorted({row['policy'] for row in rows if row['size'] == size})
        for policy in policies:
            values = [r for r in rows if r['size'] == size and r['policy'] == policy]
            summary = dict(runs=len(values), successes=sum(r['status'] == 'goal_reached' for r in values))
            for name in ('path_length', 'reachable_free_coverage', 'seconds', 'information_per_distance',
                         'motion_rejections', 'planning_seconds'):
                a = np.asarray([r[name] for r in values if r.get(name) is not None], dtype=float)
                summary[name] = dict(mean=float(a.mean()), std=float(a.std(ddof=1)) if len(a)>1 else None) if len(a) else None
            groups[f'{size}/{policy}'] = summary
    paired = {}
    for size in sorted({row['size'] for row in rows}):
        base = {r['seed']:r for r in rows if r['size'] == size and r['policy'] == 'nearest'}
        for policy in ('gain', 'balanced', 'tour'):
            current = {r['seed']:r for r in rows if r['size'] == size and r['policy'] == policy}
            common = sorted(base.keys() & current.keys())
            if not common:
                continue
            # All paired runs, including failures, are retained. Coverage and
            # success must be read alongside path, never infer short=favorable.
            differences = np.array([current[s]['path_length']-base[s]['path_length'] for s in common])
            margin = float(t.ppf(.975, len(common)-1)*differences.std(ddof=1)/np.sqrt(len(common))) if len(common)>1 else None
            paired[f'{size}/{policy}-nearest'] = dict(n=len(common), mean_difference=float(differences.mean()),
                ci95=None if margin is None else [float(differences.mean()-margin), float(differences.mean()+margin)],
                interpretation='path difference includes failures; also compare coverage and success')
    return dict(groups=groups, paired_path_differences=paired)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', default=str(Path(__file__).parent))
    parser.add_argument('--output', required=True)
    parser.add_argument('--sizes', nargs='+', type=int, default=[40,60,80])
    parser.add_argument('--seeds', nargs='+', type=int, default=list(range(1000,1030)))
    parser.add_argument('--policies', nargs='+', default=['nearest','gain','balanced','tour'])
    parser.add_argument('--max-steps', type=int, default=3000)
    parser.add_argument('--complete', action='store_true')
    parser.add_argument('--save-example', action='store_true')
    args = parser.parse_args()
    source = Path(args.source).resolve()
    sys.path.insert(0, str(source))
    import demo
    fingerprints = {name:hashlib.sha256((source/name).read_bytes()).hexdigest()
                    for name in ('demo.py','frontier.py','comparison_policy.py','stage.py',
                                 'topology_graph.py','astar.py','dataset.py') if (source/name).exists()}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for size in args.sizes:
        for seed in args.seeds:
            for policy in args.policies:
                factory, environments = demo.Maze2D, []
                def capture(*a, **kw):
                    env = factory(*a, **kw)
                    environments.append(env)
                    return env
                demo.Maze2D = capture
                tag = f'{output.stem}_{size}_{seed}_{policy}'
                options = dict(size=size, seed=seed, max_steps=args.max_steps, render=False,
                    manual_goal=False, benchmark=False, complete_coverage=args.complete,
                    exploration_policy=policy, output=None)
                if args.save_example and not rows:
                    options.update(output=str(output.with_name(tag+'.pkl')),
                                   replay_output=str(output.with_name(tag+'.replay.npz')))
                began = time.perf_counter()
                try:
                    with output.with_name(tag+'.log').open('w', buffering=1) as log, contextlib.redirect_stdout(log):
                        status, coverage, dataset = demo.run(**options)
                finally:
                    demo.Maze2D = factory
                elapsed = time.perf_counter()-began
                env = environments[-1]
                components, _ = label(env.map == 0)
                sx, sy = np.rint(env.start).astype(int)
                reachable = (components == components[sy,sx]) & (components != 0)
                trajectory = dataset.data
                final = trajectory[-1]['next_state'][-size*size:].reshape(size,size)
                initial = trajectory[0]['state'][-size*size:].reshape(size,size)
                length = float(dataset.metrics['total_path_length'])
                profile = dataset.metrics.get('runtime_profile', {})
                coverage90_distance = None
                distance = 0.
                stages, stage_events = [], []
                for i, transition in enumerate(trajectory):
                    distance += float(np.linalg.norm(transition['action'].astype(float)))
                    if coverage90_distance is None:
                        belief = transition['next_state'][-size*size:].reshape(size,size)
                        if np.mean(belief[reachable] != -1) >= .9:
                            coverage90_distance = distance
                    current_stage = int(transition['stage'])
                    if not stages or current_stage != stages[-1]:
                        stage_events.append([i,current_stage])
                    stages.append(current_stage)
                row = dict(size=size, seed=seed, policy=policy, status=status,
                    steps=len(trajectory), known_grid_coverage=float(coverage),
                    reachable_free_coverage=float(np.mean(final[reachable] != -1)),
                    missing_reachable_free=int(np.count_nonzero(reachable & (final == -1))),
                    path_length=length, path_to_90_free_coverage=coverage90_distance,
                    information_per_distance=float(np.count_nonzero(final != -1)-np.count_nonzero(initial != -1))/length if length else None,
                    seconds=elapsed, motion_rejections=dataset.metrics.get('motion_rejections',0),
                    planning_seconds=sum(profile.get(k,{}).get('total_seconds',0.) for k in ('selection','astar','topology')),
                    stage_events=stage_events, metrics=dataset.metrics)
                rows.append(row)
                output.write_text(json.dumps(dict(protocol=dict(sizes=args.sizes, seeds=args.seeds,
                    policies=args.policies, max_steps=args.max_steps, complete=args.complete,
                    same_map_seeds=True, ground_truth='offline evaluation only',
                    weights='preset, not validation-tuned', source_sha256=fingerprints),
                    rows=rows, summary=summarize(rows)), indent=2))
                print(json.dumps({k:v for k,v in row.items() if k not in ('metrics','stage_events')}), flush=True)


if __name__ == '__main__':
    main()
