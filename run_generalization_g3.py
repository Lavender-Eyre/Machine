from pathlib import Path
from collections import deque
from types import SimpleNamespace
import os, sys, json
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'):
    os.environ[key]='1'
import numpy as np
import run_generalization_v1 as v
root=Path(__file__).resolve().parent
out=root/'runs/generalization_g3'
old=root/'runs/hierarchical_20261017'
v.setup(root)
prov,manifest,_=v.provenance(root,old)
previous=v.read(root/'runs/generalization_v1/provenance.json')
assert prov['checkpoints']==previous['checkpoints']
assert all(prov['sources'][k]==h for k,h in previous['sources'].items())
out.mkdir(exist_ok=True)
if (out/'provenance.json').exists():
    assert prov==v.read(out/'provenance.json')
v.save(out/'provenance.json',prov)
types=['tree','loops','rooms']
def generate(kind,seed):
    rng=np.random.default_rng(seed)
    n=4 if kind=='rooms' else 7
    stride=60//n
    coords=[(stride//2+i*stride,stride//2+j*stride) for i in range(n) for j in range(n)]
    edges=[(i,j) for i in range(n*n) for j in (i+1,i+n) if j<n*n and (j==i+n or j//n==i//n)]
    rng.shuffle(edges)
    parents=list(range(n*n))
    def find(i):
        while parents[i]!=i:
            i=parents[i]
        return i
    tree,extra=[],[]
    for i,j in edges:
        a,b=find(i),find(j)
        if a!=b:
            parents[a]=b
            tree.append((i,j))
        else:
            extra.append((i,j))
    grid=np.ones((60,60),np.uint8)
    for i,j in tree+(extra[:12] if kind=='loops' else []):
        x,y=coords[i]; u,w=coords[j]
        grid[y:w+1,x:u+1]=0
    if kind=='rooms':
        for x,y in coords:
            a,b=rng.integers(3,7,size=2)
            grid[y-b:y+b+1,x-a:x+a+1]=0
    free=np.argwhere(grid==0)
    y,x=map(int,free[rng.integers(len(free))])
    start=(x,y)
    dist={start:0}
    q=deque([start])
    while q:
        x,y=q.popleft()
        for p in ((x+1,y),(x-1,y),(x,y+1),(x,y-1)):
            if not grid[p[1],p[0]] and p not in dist:
                dist[p]=dist[x,y]+1
                q.append(p)
    assert len(dist)==len(free)
    goal=max(dist,key=dist.get)
    return SimpleNamespace(map=grid,size=60,start=np.array(start,dtype=float),goal=np.array(goal,dtype=float),goal_path_distance=dist[goal])
suite_file=out/'suite.json'
if not suite_file.exists():
    (out/'maps').mkdir(exist_ok=True)
    seen={r['geometry_sha256'] for r in v.read(root/'runs/generalization_v1/suite.json')['maps']}
    for split,seeds in manifest['seeds'].items():
        for s in seeds:
            seen.add(v.geometry_hash(v.make_env(manifest['map_sizes'][split][str(s)],s).map))
    rows=[]
    for k,kind in enumerate(types):
        for i in range(10):
            seed=40001+10*k+i
            env=generate(kind,seed)
            r=v.freeze_map(out,'G3_'+kind,seed,env,5000)
            assert r['geometry_sha256'] not in seen
            seen.add(r['geometry_sha256'])
            rows.append(r)
    v.save(suite_file,dict(maps=rows,protocol=v.read(root/'runs/generalization_v1/suite.json')['protocol'] | dict(seed_start=40001,endpoint_rule='uniform free start, farthest BFS goal',max_steps=5000)))
rows=v.read(suite_file)['maps']
assert len(rows)==30
target=out/'evaluation.json'
state=v.read(target) if target.exists() else dict(episodes=[],errors=[],status='pilot')
pilot=[rows[i] for i in (0,10,20)]
for phase,batch in [('pilot',pilot),('remaining',[r for r in rows if r not in pilot])]:
    for row in batch:
        for method in v.METHODS:
            if any(r['map_id']==row['id'] and r['behavior']==method for r in state['episodes']):
                continue
            r=v.evaluate_one(str(root),str(old),str(out),row,method)
            with np.load(out/next(f for f in r['files'] if f.endswith('.trajectory.npz'))) as t:
                c=t['reachable_free_coverage']
                assert len(c)==r['steps']+1 and c[0]<1 and np.isfinite(c).all()
                assert r['steps']<=5000 and r['behavior']==method and np.isfinite(t['positions']).all()
                assert r['status'] in ('goal_reached','step_limit') or r['status']
            state['episodes'].append(r)
            v.save(target,state)
            print(len(state['episodes']),row['id'],method,r['status'],flush=True)
    if phase=='pilot':
        checks=[r for r in state['episodes'] if r['map_id'] in {m['id'] for m in pilot}]
        assert len({(r['map_id'],r['behavior']) for r in checks})==12
        v.save(out/'pilot_acceptance.json',dict(accepted=True,episodes=12,maps=[r['id'] for r in pilot],suite_sha256=v.sha(suite_file),checkpoints=prov['checkpoints']))
        state['status']='running_remaining'
        v.save(target,state)
assert len(state['episodes'])==120
state['status']='complete'
v.save(target,state)
v.write_report(out,state)
