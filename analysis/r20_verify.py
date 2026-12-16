# Independent recomputation of round 20 from raw outputs; shares no code with analysis/r20_s.py.
import json,re
from pathlib import Path
import numpy as np
RR=Path(__file__).resolve().parents[1]/'rerun'; R=RR/'r20/results/l70i'
num=re.compile(r'([0-9]*\.?[0-9]+)')
def rps(p,y):
    o=[y=='home_win',y=='draw',y=='away_win']; a=p[0]-o[0]; b=p[0]+p[1]-o[0]-o[1]; return (a*a+b*b)/2
train=[json.loads(l)['metadata']['result'] for l in open(RR/'r7f2/prompts/train_known_real.jsonl')]
br=[train.count(k)/len(train) for k in ('home_win','draw','away_win')]
def find_prompts(name):
    for d in ('r20/prompts','r19/prompts','r7f2/prompts'):
        p=RR/d/f'{name}.jsonl'
        if p.exists(): return p
    raise SystemExit('no prompts '+name)
def run(s,t):
    name=t.replace('test_p_','test_')
    meta=[json.loads(l)['metadata'] for l in open(find_prompts(name))]
    out={};bad=0
    for r in json.load(open(R/f'prob_q25_s{s}__{t}.json')):
        x=meta[int(r['sample_idx'])]; q=None
        for ln in r['raw_output'].splitlines():
            if ln.strip().replace('**','').lower().startswith('probabilities:'):
                v=[float(z) for z in num.findall(ln)][:3]
                if len(v)==3 and sum(v)>0: q=[a/sum(v) for a in v]
                break
        if q is None: bad+=1; q=br
        out[x['fixture_id']]=(rps(q,x['result']),x['home_team'],x['away_team'])
    return out,bad
S=(42,43,44); data={}; tb=0
for sy in ('19','25'):
    for mask in ('','_mask'):
        rows=[]
        for s in S:
            d={}
            for part in ('known','x'):
                o,b=run(s,f'test_p_{part}{sy}{mask}'); d.update(o); tb+=b
            rows.append(d)
        data[sy,mask]=rows
ks={sy:sorted(data[sy,''][0]) for sy in ('19','25')}
print('matches',{k:len(v) for k,v in ks.items()},'unparsed',tb)
M={k:np.array([[r[m][0] for m in ks[k[0]]] for r in v]) for k,v in data.items()}
lvl={k:float(v.mean()) for k,v in M.items()}; print({k:round(v,4) for k,v in lvl.items()})
eff=(lvl['19','_mask']-lvl['19',''])-(lvl['25','_mask']-lvl['25','']); print('effect %+.4f'%eff)
rng=np.random.default_rng(2)
idx={}
for sy in ('19','25'):
    r=data[sy,''][0]; cl=sorted({x for m in ks[sy] for x in r[m][1:]}); ix={c:i for i,c in enumerate(cl)}
    idx[sy]=(np.array([ix[r[m][1]] for m in ks[sy]]),np.array([ix[r[m][2]] for m in ks[sy]]),len(cl))
b=[]
for _ in range(4000):
    t=0; sd=rng.integers(0,3,3)
    for sy,sign in (('19',1),('25',-1)):
        h,a,n=idx[sy]; w=np.bincount(rng.integers(0,n,n),minlength=n).astype(float); W=w[h]*w[a]
        e=M[sy,'_mask'][sd].mean(0)-M[sy,''][sd].mean(0)
        t+=sign*(W*e).sum()/W.sum()
    b.append(t)
b=np.array(b); print('pigeonhole mean %+.4f SE %.4f 95%% [%+.4f, %+.4f]'%(b.mean(),b.std(ddof=1),*np.percentile(b,[2.5,97.5])))
