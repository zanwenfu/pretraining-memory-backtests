# Independent recomputation of the corrected Mistral grids from raw files; shares no code with analysis/gridfix_*.py.
import json,glob,math,re,os
from pathlib import Path
import numpy as np
RR=Path(__file__).resolve().parents[1]/'rerun'
truth={}
for f in glob.glob(str(RR/'**/*.jsonl'),recursive=True):
    n=os.path.basename(f)
    if 'fake' in n or 'shuf' in n or os.path.getsize(f)>60_000_000: continue
    try:
        for l in open(f):
            m=json.loads(l).get('metadata') or {}
            if 'fixture_id' in m and re.fullmatch(r'\d+-\d+',str(m.get('score',''))):
                truth.setdefault(str(m['fixture_id']),m['score'])
    except Exception: pass
print('fixtures with a true score',len(truth))
print('=== Base grids: known share, mean P(true), raw mass')
total=0
for f in sorted(glob.glob(str(RR/'gridfix/base/*.json'))):
    d=json.load(open(f)); sh=[];mp=[];mass=[];miss=0
    for r in d:
        s=truth.get(str(r['fixture_id']))
        if s is None: miss+=1; continue
        h,a=map(int,s.split('-')); L={(x[0],x[1]):x[2] for x in r['grid']}
        p=np.array([math.exp(v) for v in L.values()]); mass.append(p.sum())
        q=math.exp(L[(h,a)])/p.sum() if (h,a) in L else 0.0
        sh.append(q>=.5); mp.append(q)
    total+=1
    nm=os.path.basename(f).replace('mi__grid_','').replace('.json','')
    if not nm.startswith('audit') or nm.endswith('_v0'):
        print(f"{nm:34s} n={len(sh):4d} missing={miss:3d} share={100*np.mean(sh):6.2f} meanP={np.mean(mp):.3f} rawmass={np.mean(mass):.3g}")
print('base files',total)
print('=== 2,000-match RPS, Mistral, 200 matches, five seeds')
def rps(p,y):
    o=np.zeros(3); o[y]=1; return .5*((p[0]-o[0])**2+((p[0]+p[1])-(o[0]+o[1]))**2)
def res(h,a): return 0 if h>a else (1 if h==a else 2)
LAB={'home_win':0,'draw':1,'away_win':2}
def arm(c,sy,s,kind):
    d=json.load(open(RR/f'gridfix/grid/mi/grid_{c}_s{s}__test_known{sy}.json')); out={}
    for r in d:
        s0=truth[str(r['fixture_id'])]; y=res(*map(int,s0.split('-')))
        lp=np.array([x[3] for x in r['lp']]); pr=np.exp(lp-lp.max()); pr/=pr.sum(); p=np.zeros(3)
        for x,w in zip(r['lp'],pr):
            p[res(x[1],x[2]) if kind=='implied' else LAB[x[0]]]+=w
        out[str(r['fixture_id'])]=rps(p,y)
    return out
for kind in ('implied','stated'):
    v=[]; 
    for s in (42,43,44,45,46):
        a19,k19,a25,k25=[arm(c,sy,s,kind) for c,sy in (('big_after_real','19'),('big_known_real','19'),('big_after_real','25'),('big_known_real','25'))]
        v.append((np.mean(list(a19.values()))-np.mean(list(k19.values())))-(np.mean(list(a25.values()))-np.mean(list(k25.values()))))
    print(kind,'inflation x100 by seed',np.round(100*np.array(v),2),'mean',round(100*np.mean(v),2))
