"""Paired held-out evaluation: learned viewpoint choices and shared A* control."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import numpy as np

from .highlevel_adapter import FEATURE_SPEC
from .highlevel_collect import run_episode, write_json


def aggregate(rows):
    if not rows:
        return {}
    scalar = ('path_length','steps','decisions','reachable_free_coverage','known_grid_coverage',
              'motion_rejections','seconds','goal_distance')
    return dict(episodes=len(rows), goal_reached=sum(r['goal_reached'] for r in rows),
        task_success_95=sum(r['task_success_95'] for r in rows),
        task_success_99=sum(r['task_success_99'] for r in rows),
        **{'mean_'+key:float(np.mean([row[key] for row in rows])) for key in scalar},
        mean_successful_path_length=float(np.mean([r['path_length'] for r in rows if r['task_success_95']]))
            if any(r['task_success_95'] for r in rows) else None)


def summarize(result):
    result['aggregate'] = {method:aggregate([r for r in result['episodes'] if r['behavior']==method])
                           for method in result['methods']}
    result['by_size'] = {str(size):{method:aggregate([r for r in result['episodes']
        if r['behavior']==method and r['size']==size]) for method in result['methods']}
        for size in sorted({r['size'] for r in result['episodes']})}
    baseline = {r['seed']:r for r in result['episodes'] if r['behavior']=='balanced'}
    paired = {}
    for method in ('bc','iql','random'):
        pairs = [(r,baseline[r['seed']]) for r in result['episodes'] if r['behavior']==method
                 and r['task_success_95'] and r['seed'] in baseline and baseline[r['seed']]['task_success_95']]
        paired[method] = dict(matched_successful_maps=len(pairs),
            mean_path_ratio_to_balanced=float(np.mean([a['path_length']/b['path_length'] for a,b in pairs])) if pairs else None,
            pooled_path_ratio_to_balanced=sum(a['path_length'] for a,b in pairs)/sum(b['path_length'] for a,b in pairs) if pairs else None)
    result['paired_successful_maps'] = paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--models', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument('--workers', type=int, default=3)
    parser.add_argument('--split', choices=['validation','test'], default='test')
    parser.add_argument('--methods', nargs='+', choices=['iql','bc','balanced','random'],
                        default=['iql','bc','balanced','random'])
    args = parser.parse_args()
    if args.workers < 1 or len(args.methods)!=len(set(args.methods)):
        parser.error('Positive worker count and unique methods required')
    manifest = json.loads(args.manifest.read_text(encoding='utf-8'))
    if manifest['errors'] or manifest['feature_spec'] != FEATURE_SPEC:
        raise ValueError('Incomplete or incompatible collection manifest')
    expected = {(split,seed,behavior) for split in ('train','validation')
                for seed in manifest['seeds'][split] for behavior in ('balanced','gain')}
    actual = [(row['split'],row['seed'],row['behavior']) for row in manifest['episodes']]
    if len(actual) != len(set(actual)) or set(actual) != expected:
        raise ValueError('Collection is incomplete: expected both behavior runs on every declared learning map')
    for name,digest in manifest['source_sha256'].items():
        if hashlib.sha256((args.source/name).read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Collector/evaluator source changed: {name}')
    if set(manifest['seeds'][args.split]) & set(manifest['seeds']['train']):
        raise ValueError('Evaluation map leakage')
    args.out.mkdir(parents=True,exist_ok=False)
    manifest_digest=hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    checkpoint_hashes={}
    for method in args.methods:
        if method in ('iql','bc'):
            import torch
            path=args.models/f'{method}_final.pt'
            value=torch.load(path,map_location='cpu',weights_only=False)
            if (value['feature_spec']!=FEATURE_SPEC or value['manifest_sha256']!=manifest_digest
                    or value.get('algorithm') != method or value.get('schema_version') != 1):
                raise ValueError('Checkpoint training-data contract mismatch')
            checkpoint_hashes[method]=hashlib.sha256(path.read_bytes()).hexdigest()
    result=dict(schema_version=1,kind='paired_highlevel_viewpoint_policy_evaluation',
        manifest_sha256=manifest_digest,checkpoint_sha256=checkpoint_hashes,
        split=args.split,seeds=manifest['seeds'][args.split],methods=args.methods,
        protocol=manifest['protocol'],episodes=[],errors=[],
        attribution='Network chooses viewpoint. Shared A* executes routes; shared online completion audit controls final-goal navigation.',
        limitations=['One training seed and 15 held-out maps are an initial experiment, not a statistical superiority claim.',
            'Ground truth is used after each episode for reachable-free coverage only.',
            'Short failed trajectories are not counted as efficient successful routes.'])
    write_json(args.out/'evaluation.json',result)
    jobs=[]
    for seed in result['seeds']:
        size=manifest['map_sizes'][args.split][str(seed)]
        for method in args.methods:
            job=dict(source=str(args.source.resolve()),out=str(args.out/'episodes'),
                size=size,seed=seed,split=args.split,name=method,
                max_steps=manifest['protocol']['max_steps'],save_options=False)
            if method in ('iql','bc'):
                job['checkpoint']=str((args.models/f'{method}_final.pt').resolve())
            else:
                job.update(behavior=method,epsilon=0.)
            jobs.append(job)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_episode,job):job for job in jobs}
        for future in as_completed(futures):
            job=futures[future]
            try:
                row=future.result()
                result['episodes'].append(row)
                print(json.dumps({k:row[k] for k in ('seed','size','behavior','status','reachable_free_coverage','path_length','steps','seconds')}),flush=True)
            except Exception as exc:
                error=dict(seed=job['seed'],size=job['size'],method=job['name'],error=repr(exc))
                result['errors'].append(error)
                print(json.dumps(error),flush=True)
            result['episodes'].sort(key=lambda r:(r['size'],r['seed'],r['behavior']))
            summarize(result)
            write_json(args.out/'evaluation.json',result)
    print(json.dumps(result['aggregate'],indent=2),flush=True)
    if result['errors']:
        raise SystemExit(1)


if __name__=='__main__':
    main()
