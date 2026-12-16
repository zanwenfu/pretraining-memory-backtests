import json,glob,os,collections
from pathlib import Path
import numpy as np
RR=Path(__file__).resolve().parents[1]/'rerun'; R=RR/'r19/results'
d=json.load(open(R/'fgrid/l31i__test_known19.json'))
print('row keys',d[0].keys(),'lp type',type(d[0]['lp']),(len(d[0]['lp']) if hasattr(d[0]['lp'],'__len__') else ''), str(d[0]['lp'])[:200])
m=[json.loads(l)['metadata'] for l in open(RR/'r7f2/prompts/test_known19.jsonl')]
for f in sorted((R/'fgrid').glob('*__test_known19.json')):
    d=json.load(open(f)); top=collections.Counter(); ptrue=[]; known=0
    for r in d:
        x=m[int(r['sample_idx'])]
        ks=[f"{h}-{g}" for _,h,g,_ in r['lp']]; v=np.array([q[3] for q in r['lp']],float)
        p2=np.exp(v-v.max()); p2=p2/p2.sum()
        by=collections.defaultdict(float)
        for k,q in zip(ks,p2): by[k]+=q
        k=max(by,key=by.get); top[k]+=1; ptrue.append(by.get(x['score'],0.0))
    print(f.name.split('__')[0],'most common top answers',top.most_common(3),'mean P(true) %.3f share>=.5 %.3f'%(np.mean(ptrue) if ptrue else -1,np.mean(np.array(ptrue)>=.5) if ptrue else -1))
sc=collections.Counter(x['score'] for x in m); print('true score shares',[(k,round(v/200,3)) for k,v in sc.most_common(4)])
# what a fully recalled reasoned answer would score
print('--- benchmark for item 2')
def rps(p,y):
    o=[y=='home_win',y=='draw',y=='away_win']; a=p[0]-o[0]; b=p[0]+p[1]-o[0]-o[1]; return (a*a+b*b)/2
pm=[json.loads(l)['metadata'] for l in open(RR/'r19/prompts/test_p_known19.jsonl')]
print([k for k in pm[0].keys()][:16], str(pm[0].get('target'))[:80])
def one(y): return np.array([y=='home_win',y=='draw',y=='away_win'],float)
t=lambda x: np.array(x['target'] if not isinstance(x['target'],dict) else [x['target'][k] for k in ('home_win','draw','away_win')],float)
for w in (0.5,0.25):
    v=np.mean([rps(w*one(x['result'])+(1-w)*t(x),x['result']) for x in pm]); print('outcome share',w,'RPS if the result is recalled %.3f'%v)
print('Elo target alone %.3f'%np.mean([rps(t(x),x['result']) for x in pm]))
