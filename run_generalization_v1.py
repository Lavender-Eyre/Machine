"""Frozen-checkpoint evaluation: original 15 maps, G1 layouts, G2 sizes.

Uses an environment subclass in the evaluation process; production code and
historical artifacts are never edited. No training or fallback policy.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

METHODS = ('balanced', 'random', 'bc', 'iql')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1048576), b''):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, data):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    temp.replace(path)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def setup(source):
    os.environ.setdefault('MPLBACKEND', 'Agg')
    sys.dont_write_bytecode = True
    source = str(Path(source).resolve())
    if source not in sys.path:
        sys.path.insert(0, source)


def provenance(source, original):
    manifest = read(original / 'data/manifest.json')
    training = read(original / 'models/training_summary.json')
    evaluation = read(original / 'evaluation/evaluation.json')
    mh = sha(original / 'data/manifest.json')
    check(mh == training['manifest_sha256'] == evaluation['manifest_sha256'], 'Manifest provenance mismatch')
    check(not manifest['errors'] and not evaluation['errors'], 'Archived experiment contains errors')
    expected = dict(manifest['source_sha256'])
    expected.update({'offline_rl/' + k: v for k, v in training['config']['source_sha256'].items()})
    for name, digest in expected.items():
        check(sha(source / name) == digest, 'Historical source changed: ' + name)
    checkpoints = {}
    for method in ('bc', 'iql'):
        digest = sha(original / 'models' / (method + '_final.pt'))
        check(digest == training['methods'][method]['sha256'] == evaluation['checkpoint_sha256'][method],
              'Checkpoint changed: ' + method)
        checkpoints[method] = digest
    # Freeze all production Python dependencies, including modules outside the old manifest.
    paths = list(source.glob('*.py')) + list((source / 'offline_rl').glob('*.py'))
    sources = {str(p.relative_to(source)): sha(p) for p in paths if not p.name.startswith('test_')}
    import numpy, scipy, matplotlib, torch
    return dict(manifest_sha256=mh, checkpoints=checkpoints, sources=sources,
                runner_sha256=sha(__file__), python=sys.version, executable=sys.executable,
                versions=dict(numpy=numpy.__version__, scipy=scipy.__version__,
                              matplotlib=matplotlib.__version__, torch=torch.__version__)), manifest, evaluation


def geometry_hash(grid):
    import numpy as np
    return hashlib.sha256(np.asarray(grid.shape, dtype='<i8').tobytes()
                          + np.asarray(grid, dtype='uint8').tobytes()).hexdigest()


def make_env(size, seed):
    import numpy as np
    from maze_env import Maze2D
    np.random.seed(seed)
    return Maze2D(size=size, dynamic=False, dynamic_walls=False, num_dynamic=0)


def freeze_map(output, group, seed, env, budget):
    import numpy as np
    from astar import AStar
    belief = np.asarray(env.map, dtype=np.int8)
    route = AStar(robot_radius=.2, safety_margin=.05).search(env.start, env.goal, belief)
    check(bool(route), 'Geometrically invalid map: ' + str(seed))
    map_id = f'{group}_{env.size}_{seed}'
    relative = 'maps/' + map_id + '.npz'
    np.savez_compressed(output / relative, grid=env.map, start=env.start, goal=env.goal,
                        goal_path_distance=env.goal_path_distance)
    return dict(id=map_id, group=group, seed=seed, size=env.size, max_steps=budget,
                file=relative, sha256=sha(output / relative), geometry_sha256=geometry_hash(env.map))


def build_suite(output, manifest, per_size):
    rows, rejected = [], []
    historical_geometries = set()
    historical_seeds = set()
    for split, seeds in manifest['seeds'].items():
        for seed in seeds:
            size = manifest['map_sizes'][split][str(seed)]
            env = make_env(size, seed)
            historical_seeds.add(seed)
            historical_geometries.add(geometry_hash(env.map))
            if split == 'test':
                rows.append(freeze_map(output, 'reproduction', seed, env, 5000))
    seen = set(historical_geometries)
    seed = 30000
    for group, sizes in (('G1', (40, 60, 80)), ('G2', (50, 70, 100))):
        for size in sizes:
            accepted = 0
            attempts = 0
            while accepted < per_size:
                seed += 1
                attempts += 1
                check(attempts <= 10000, 'Too many invalid/duplicate maps')
                if seed in historical_seeds:
                    continue
                env = make_env(size, seed)
                identity = geometry_hash(env.map)
                if identity in seen:
                    rejected.append(dict(seed=seed, size=size, reason='duplicate_geometry'))
                    continue
                try:
                    row = freeze_map(output, group, seed, env, 10000 if size == 100 else 5000)
                except ValueError as exc:
                    rejected.append(dict(seed=seed, size=size, reason=str(exc)))
                    continue
                seen.add(identity)
                rows.append(row)
                accepted += 1
                print('MAP:', row['id'], flush=True)
    return dict(schema_version=1, maps=rows, rejected_geometry=rejected,
                protocol=dict(sensor_range=12, sensor_rays=32, detail_scan=False,
                complete_coverage=True, residual_cell_limit=0, robot_radius=.2,
                safety_margin=.05, max_candidates=32, goal_tolerance=1e-5,
                success_coverage=.99, seed_start=30000, per_size=per_size,
                frozen_weights=True, train_on_test=False))


def evaluate_one(source, original, output, row, method):
    setup(source)
    import numpy as np
    import demo
    from offline_rl.highlevel_collect import run_episode
    path = Path(output) / row['file']
    check(sha(path) == row['sha256'], 'Frozen map changed')
    with np.load(path, allow_pickle=False) as data:
        grid, start, goal = (data[k].copy() for k in ('grid', 'start', 'goal'))
        distance = int(data['goal_path_distance'])
    base = demo.Maze2D

    class FrozenMaze(base):
        def generate_map(self):
            check(self.size == len(grid), 'Frozen map size mismatch')
            self.map = grid.copy()

        def random_free(self):
            return start.copy()

        def sample_distant_goal(self, minimum=None):
            self.goal_path_distance = distance
            return goal.copy()

    demo.Maze2D = FrozenMaze
    folder = Path(output) / 'episodes' / row['id'] / method
    job = dict(source=source, out=str(folder), size=row['size'], seed=row['seed'],
               split='test', name=method, max_steps=row['max_steps'], save_options=False)
    if method in ('bc', 'iql'):
        job['checkpoint'] = str(Path(original) / 'models' / (method + '_final.pt'))
    else:
        job.update(behavior=method, epsilon=0.)
    try:
        result = run_episode(job)
    finally:
        demo.Maze2D = base
    check(np.allclose(result['start'], start) and np.allclose(result['goal'], goal), 'Endpoint changed')
    result.update(map_id=row['id'], group=row['group'], max_steps=row['max_steps'],
                  map_sha256=row['sha256'], action_random_seed=row['seed'] + 593)
    result['files'] = {str(p.relative_to(output)): sha(p) for p in folder.iterdir() if p.is_file()}
    return result


def summarize(records):
    import numpy as np
    result = []
    for group, size in sorted({(r['group'], r['size']) for r in records}):
        baseline = {r['map_id']: r for r in records if r['group'] == group
                    and r['size'] == size and r['behavior'] == 'balanced'}
        for method in METHODS:
            rows = [r for r in records if (r['group'], r['size'], r['behavior']) == (group, size, method)]
            if not rows:
                continue
            pairs = [(r, baseline[r['map_id']]) for r in rows if r['task_success_99']
                     and r['map_id'] in baseline and baseline[r['map_id']]['task_success_99']]
            achieved90 = [r['path_to_90_free_coverage'] for r in rows if r['path_to_90_free_coverage'] is not None]
            result.append(dict(group=group, size=size, method=method, episodes=len(rows),
                success=sum(r['task_success_99'] for r in rows),
                mean_coverage=float(np.mean([r['reachable_free_coverage'] for r in rows])),
                paired_maps=len(pairs),
                paired_mean_path_ratio=float(np.mean([a['path_length']/b['path_length'] for a,b in pairs])) if pairs else None,
                reached90=len(achieved90), mean_path_to90=float(np.mean(achieved90)) if achieved90 else None,
                motion_rejections=sum(r['motion_rejections'] for r in rows),
                statuses=dict(Counter(r['status'] for r in rows))))
    return result


def write_report(output, state):
    import numpy as np
    summary = summarize(state['episodes'])
    save(output / 'summary.json', summary)
    if summary:
        with (output / 'summary.csv').open('w', encoding='utf-8-sig', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(summary[0]))
            writer.writeheader()
            writer.writerows(summary)
    lines = ['# 泛化评测', '', '状态：' + state['status'], '',
        '权重固定；成功要求覆盖至少99%且到达终点。路径比仅统计与Balanced共同成功的地图。',
        '耗时属于运行成本记录，不作为并发条件下的速度优势证据。', '',
        '| 组 | 尺寸 | 方法 | 成功/已完成 | 平均覆盖 | 配对地图数 | 平均路径比 |',
        '|---|---:|---|---:|---:|---:|---:|']
    for r in summary:
        ratio = '-' if r['paired_mean_path_ratio'] is None else f"{r['paired_mean_path_ratio']:.4f}"
        lines.append(f"|{r['group']}|{r['size']}|{r['method']}|{r['success']}/{r['episodes']}|{r['mean_coverage']:.2%}|{r['paired_maps']}|{ratio}|")
    lines += ['', '尚未完成的任务不视为成功；程序异常单列于 evaluation.json 的 errors。',
              '原实验复测差异单列于 reproduction_differences.json。',
              '本轮只有一组已训练权重，尚未检验训练随机性的稳定性。']
    (output / 'REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    # Fixed lowest seed for each group/size; never select by favorable performance.
    import matplotlib.pyplot as plt
    if summary:
        labels = sorted({(r['group'], r['size']) for r in summary})
        fig, ax = plt.subplots(figsize=(12, 5))
        for j, method in enumerate(METHODS):
            values = [next((r['success']/r['episodes'] for r in summary if
                      (r['group'], r['size'], r['method']) == (g, s, method)), float('nan')) for g,s in labels]
            ax.bar([i + (j-1.5)*.2 for i in range(len(labels))], values, width=.2, label=method)
        ax.set_xticks(range(len(labels)), [f'{g}/{s}' for g,s in labels])
        ax.set_ylim(0, 1.05)
        ax.set_ylabel('Task success rate (coverage >= 99%)')
        ax.legend()
        fig.tight_layout()
        fig.savefig(output / 'success_rates.png', dpi=160)
        plt.close(fig)
        baseline = {r['map_id']: r for r in state['episodes'] if r['behavior'] == 'balanced'}
        fig, ax = plt.subplots(figsize=(12, 5))
        ticks, ticklabels = [], []
        index = 0
        for group, size in labels:
            for method in ('bc', 'iql', 'random'):
                values = [r['path_length']/baseline[r['map_id']]['path_length']
                          for r in state['episodes'] if (r['group'], r['size'], r['behavior']) == (group,size,method)
                          and r['task_success_99'] and r['map_id'] in baseline
                          and baseline[r['map_id']]['task_success_99']]
                if values:
                    ax.scatter([index]*len(values), values, s=14)
                    ticks.append(index)
                    ticklabels.append(f'{group}/{size}/{method}')
                    index += 1
        ax.axhline(1., color='black', linestyle='--')
        ax.set_xticks(ticks, ticklabels, rotation=70, ha='right')
        ax.set_ylabel('Paired path ratio to balanced (both successful)')
        fig.tight_layout()
        fig.savefig(output / 'paired_path_ratios.png', dpi=160)
        plt.close(fig)
        suite = read(output / 'suite.json')
        for group, size in labels:
            chosen = min((r for r in suite['maps'] if (r['group'],r['size']) == (group,size)), key=lambda r:r['seed'])
            with np.load(output / chosen['file'], allow_pickle=False) as data:
                grid = data['grid'].copy()
            fig, axes = plt.subplots(2, 2, figsize=(10, 10))
            for ax, method in zip(axes.flat, METHODS):
                ax.imshow(grid, cmap='gray_r', origin='lower', vmin=0, vmax=1)
                record = next((r for r in state['episodes'] if r['map_id']==chosen['id'] and r['behavior']==method), None)
                ax.set_title(method + (': '+record['status'] if record else ': pending'))
                if record:
                    filename = next(k for k in record['files'] if k.endswith('.trajectory.npz'))
                    with np.load(output / filename, allow_pickle=False) as data:
                        p = data['positions']
                        ax.plot(p[:,0], p[:,1], linewidth=.7, color='tab:blue')
                        ax.scatter(*data['start'], color='green', s=25)
                        ax.scatter(*data['goal'], color='red', s=25)
            fig.suptitle(chosen['id'] + ' (lowest seed, fixed selection)')
            fig.tight_layout()
            fig.savefig(output / ('trajectory_'+chosen['id']+'.png'), dpi=140)
            plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path.cwd())
    parser.add_argument('--run', type=Path, default=Path('runs/hierarchical_20261017'))
    parser.add_argument('--out', type=Path, default=Path('runs/generalization_v1'))
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--per-size', type=int, default=10)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--build-only', action='store_true')
    args = parser.parse_args()
    check(args.workers > 0 and args.per_size > 0, 'Counts must be positive')
    source, original, output = args.source.resolve(), args.run.resolve(), args.out.resolve()
    check(not output.is_relative_to(original), 'Output must not be inside the historical run')
    for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
        os.environ[key] = '1'
    setup(source)
    prov, manifest, historical = provenance(source, original)
    output.mkdir(parents=True, exist_ok=args.resume)
    if (output / 'suite.json').exists():
        suite = read(output / 'suite.json')
        check(read(output / 'provenance.json') == prov, 'Resume provenance changed')
        check(suite['protocol']['per_size'] == args.per_size, 'Resume map count changed')
        for row in suite['maps']:
            check(sha(output / row['file']) == row['sha256'], 'Map hash changed: ' + row['id'])
    else:
        (output / 'maps').mkdir(exist_ok=True)
        save(output / 'provenance.json', prov)
        suite = build_suite(output, manifest, args.per_size)
        save(output / 'suite.json', suite)
    print('SUITE:', len(suite['maps']), 'maps;', len(suite['maps'])*4, 'episodes', flush=True)
    if args.build_only:
        return
    target = output / 'evaluation.json'
    state = read(target) if target.exists() else dict(episodes=[], errors=[], status='running')
    for row in state['episodes']:
        for name, digest in row['files'].items():
            check(sha(output / name) == digest, 'Completed episode file changed: ' + name)
    # Original-map phase must pass before new-map episodes can start.
    for phase in ('reproduction', 'generalization'):
        state['status'] = 'running_' + phase
        done = {(r['map_id'], r['behavior']) for r in state['episodes']}
        jobs = [(r, m) for r in suite['maps'] for m in METHODS
                if (r['group'] == 'reproduction') == (phase == 'reproduction') and (r['id'], m) not in done]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(evaluate_one, str(source), str(original), str(output), r, m): (r,m) for r,m in jobs}
            for future in as_completed(futures):
                row, method = futures[future]
                state['errors'] = [e for e in state['errors'] if (e['map_id'], e['method']) != (row['id'], method)]
                try:
                    result = future.result()
                    state['episodes'].append(result)
                    print(f"DONE {len(state['episodes'])}/{len(suite['maps'])*4} {row['id']} {method}: "
                          f"{result['status']} coverage={result['reachable_free_coverage']:.4f} path={result['path_length']:.2f}", flush=True)
                except Exception:
                    error = dict(map_id=row['id'], method=method, traceback=traceback.format_exc())
                    state['errors'].append(error)
                    print('ERROR:', error, flush=True)
                save(target, state)
        if state['errors']:
            state['status'] = 'incomplete_errors'
            save(target, state)
            write_report(output, state)
            raise SystemExit('Episode errors recorded. Fix the cause and resume the same directory.')
        if phase == 'reproduction':
            old = {(r['seed'], r['behavior']): r for r in historical['episodes']}
            differences = []
            rows = [r for r in state['episodes'] if r['group'] == 'reproduction']
            check(len(rows) == len(manifest['seeds']['test'])*4, 'Incomplete reproduction')
            for r in rows:
                reference = old[(r['seed'], r['behavior'])]
                for key in ('status', 'reachable_free_coverage', 'path_length'):
                    a, b = r[key], reference[key]
                    if (a != b if isinstance(a, str) else abs(a-b) > (1e-3 if key == 'path_length' else 1e-8)):
                        differences.append(dict(seed=r['seed'], method=r['behavior'], metric=key, old=b, current=a))
            save(output / 'reproduction_differences.json', differences)
            if differences:
                state['status'] = 'blocked_reproduction_difference'
                save(target, state)
                write_report(output, state)
                raise SystemExit('Reproduction differs; inspect differences before proceeding to new maps.')
    state['status'] = 'complete'
    save(target, state)
    write_report(output, state)
    print('COMPLETE:', output / 'REPORT.md', flush=True)


if __name__ == '__main__':
    main()
