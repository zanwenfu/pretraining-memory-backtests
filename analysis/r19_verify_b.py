import json,re
from pathlib import Path
import numpy as np
RR=Path(__file__).resolve().parents[1]/'rerun'; R=RR/'r19/results'; P=RR/'r19/prompts'
CELLS=("known_real","known_fake","unknown_real","unknown_fake"); SIGN=(1,-1,-1,1); SEEDS=(42,43,44,45,46)
print('--- item 7')
mo={f:[json.loads(l)['metadata'] for l in open(P/f'placebo_same{s}.jsonl')] for f,s in (('orig',''),('neg','_neg'))}
ans={f:{m['id']:m['answer']=='yes' for m in mo[f]} for f in mo}
ids=[m['id'] for m in mo['orig']]
print('yes rate orig %.3f neg %.3f n %d'%(np.mean(list(ans['orig'].values())),np.mean(list(ans['neg'].values())),len(ids)), 'answers opposite on every question:', all(ans['orig'][i]!=ans['neg'][i] for i in ids))
for tag in ('q7i','g2i','mi','l70i','l31i'):
    pr={'orig':RR/'r10q/results/probe'/f'{tag}__fb_market.json','neg':R/'probe'/f'{tag}__same_neg.json'}
    pb={f:{r['id']:r['lp_yes']>r['lp_no'] for r in json.load(open(p))['rows']} for f,p in pr.items()}
    kn=[i for i in ids if pb['orig'].get(i)==ans['orig'][i] and pb['neg'].get(i)==ans['neg'][i]]
    def acc(sub):
        t=0
        for c,w in zip(CELLS,SIGN):
            v=[]
            for s in SEEDS:
                for f,st in (('orig','placebo_same'),('neg','placebo_same_neg')):
                    x={r['id']:r['lp_yes']>r['lp_no'] for r in json.load(open(R/'yesno'/tag/f'{c}_s{s}__{st}.json'))['rows']}
                    v.append(np.mean([x[i]==ans[f][i] for i in sub]))
            t+=w*np.mean(v)
        return 100*t
    y={}
    for f,st in (('orig','placebo_same'),('neg','placebo_same_neg')):
        y[f]=np.mean([np.mean([r['lp_yes']>r['lp_no'] for r in json.load(open(R/'yesno'/tag/f'known_fake_s{s}__{st}.json'))['rows']]) for s in SEEDS])
    print(tag,'n',len(kn),'placebo-known %.1f all %.1f'%(acc(kn),acc(ids)),'known_fake yes rate orig %.2f neg %.2f'%(y['orig'],y['neg']))
print('--- item 2 recall effect, own parser')
num=re.compile(r'([0-9]*\.?[0-9]+)')
def rps(p,y):
    o=[1.0 if y=='home_win' else 0.0,1.0 if y=='draw' else 0.0,1.0 if y=='away_win' else 0.0]
    a=p[0]-o[0]; b=p[0]+p[1]-o[0]-o[1]; return (a*a+b*b)/2
def score(tag,cell,t,br=(0.46,0.24,0.30)):
    m=[json.loads(l)['metadata'] for l in open(RR/'r7f2/prompts'/f'{t}.jsonl')]
    out=[];bad=0
    for s in (42,43,44):
        for r in json.load(open(R/tag/f"{cell}_s{s}__{t.replace('test_','test_p_')}.json")):
            x=m[int(r['sample_idx'])]; q=None
            for ln in r['raw_output'].splitlines():
                if ln.strip().replace('**','').lower().startswith('probabilities:'):
                    v=[float(z) for z in num.findall(ln)][:3]
                    if len(v)==3 and sum(v)>0: q=[a/sum(v) for a in v]
                    break
            if q is None: bad+=1; q=br
            out.append(rps(q,x['result']))
    return np.mean(out),bad
for tag,c in (('l70i','prob_outcome'),('l70i','prob_elo'),('l31i','prob_outcome')):
    v={t:score(tag,c,t) for t in ('test_known19','test_known19_mask','test_known25','test_known25_mask')}
    e=(v['test_known19_mask'][0]-v['test_known19'][0])-(v['test_known25_mask'][0]-v['test_known25'][0])
    print(tag,c,{k[5:]:round(a,3) for k,(a,b) in v.items()},'effect %+.3f'%e,'unparsed',[b for a,b in v.values()])
print('--- no-adapter training-prompt grid')
fs=sorted((R/'fgrid').glob('*'))[:40]; print(len(list((R/'fgrid').glob('*'))),[f.name for f in fs[:6]])
d=json.load(open(fs[0])); print(type(d), list(d.keys())[:8] if isinstance(d,dict) else (d[0].keys() if isinstance(d[0],dict) else d[0]))
