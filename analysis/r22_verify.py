# Independent recomputation of round 22 from raw outputs; shares no code with the analyst's round 22 scripts.
import json,re,math
from pathlib import Path
import numpy as np
from scipy import stats
RR=Path(__file__).resolve().parents[1]/'rerun'; R=RR/'r22/results/o7i'
SC=re.compile(r'Score:\s*\**\s*(\d+)\s*[-–—:]\s*(\d+)')
S=(42,43,44); ARM={'KR':'known_real','KF':'known_fake','UR':'unknown_real','UF':'unknown_fake'}
unread=[0,0]
def M(t): return [json.loads(l)['metadata'] for l in open(RR/f'r7f2/prompts/{t}.jsonl')]
META={t:M(t) for t in ('test_known19','test_known25','test_known19_mask','test_known25_mask')}
def load(a,s,t):
    m=META[t]; o={}
    for r in json.load(open(R/f'{ARM[a]}_s{s}__{t}.json')):
        x=m[int(r['sample_idx'])]; g=SC.search(r['raw_output']); unread[0]+=1; unread[1]+=g is None
        o[int(r['sample_idx'])]=(1.0 if g and f"{int(g[1])}-{int(g[2])}"==x['score'] else 0.0)
    return o
def mat(a,t):
    D=[load(a,s,t) for s in S]; ix=sorted(D[0]); return np.array([[d[i] for i in ix] for d in D]),ix
def contrast(terms):
    """terms: list of (weight,arm,test). Returns point, 90% and 95% club_t, df."""
    tests=sorted({t for _,_,t in terms}); tot=0; vd=0; vi=0; sv=np.zeros(3); per={}
    for w,a,t in terms:
        X,ix=mat(a,t); per.setdefault(t,[np.zeros(len(ix)),ix]); per[t][0]+=w*X.mean(0)
    arms={}
    for w,a,t in terms:
        X,_=mat(a,t); arms.setdefault(a,np.zeros(3)); arms[a]+=w*X.mean(1)
    for t,(e,ix) in per.items():
        tot+=e.mean(); r=e-e.mean(); n=len(ix)
        cl=[{META[t][i]['home_team'],META[t][i]['away_team']} for i in ix]
        sh=np.array([[bool(cl[a]&cl[b]) for b in range(n)] for a in range(n)])
        vd+=float((np.outer(r,r)*sh).sum())/n**2; vi+=float((r**2).sum())/n**2
    va=[np.var(v,ddof=1)/3 for v in arms.values()]; vs=sum(va); vc=max(vd,vi); v=vc+vs
    df=v**2/(vc**2/19+sum(x**2/2 for x in va)); se=math.sqrt(v)
    a=stats.t.ppf(.95,df); b=stats.t.ppf(.975,df)
    return 100*tot,100*(tot-a*se),100*(tot+a*se),100*(tot-b*se),100*(tot+b*se),df
K19,K25,M19,M25='test_known19','test_known25','test_known19_mask','test_known25_mask'
for n,t in (('I, interaction 2019-20',[(1,'KR',K19),(-1,'KF',K19),(-1,'UR',K19),(1,'UF',K19)]),
            ('T, known twin 2019-20',[(1,'KR',K19),(-1,'KF',K19)]),
            ('Unknown twin 2019-20',[(1,'UR',K19),(-1,'UF',K19)]),
            ('T on 2025-26',[(1,'KR',K25),(-1,'KF',K25)]),
            ('T names hidden 2019-20',[(1,'KR',M19),(-1,'KF',M19)]),
            ('Net unlock UR',[(1,'UR',K19),(-1,'UR',M19),(-1,'UR',K25),(1,'UR',M25)])):
    r=contrast(t); print(f"{n:26s} {r[0]:+.1f} 90% [{r[1]:+.1f},{r[2]:+.1f}] 95% [{r[3]:+.1f},{r[4]:+.1f}] df {r[5]:.1f}")
for a in ARM:
    print(a,*(f"{t}: "+' '.join(f"{100*np.mean(list(load(a,s,t).values())):.1f}" for s in S) for t in (K19,K25,M19)))
print('answers',unread[0],'unread',unread[1])
