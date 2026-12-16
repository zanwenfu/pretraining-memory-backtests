# Independent recomputation of round 21 from raw outputs; shares no code with analysis/r21_s.py.
import json,re,math,glob
from pathlib import Path
import numpy as np
from scipy import stats
RR=Path(__file__).resolve().parents[1]/'rerun'
SC=re.compile(r'Score:\s*\**\s*(\d+)\s*[-–—:]\s*(\d+)')
HY=re.compile(r'Score:\s*\**\s*(\d+)\s*-\s*(\d+)')
TAGS=('l31i','mi','g3i'); SEEDS=(42,43,44)
ARMS={'KR':'big_known_real','KF':'big_known_fake','AR':'big_after_real','AF':'big_after_fake'}
def meta(p): return [json.loads(l)['metadata'] for l in open(RR/p)]
M={(sy,'200'):meta(f'r7f2/prompts/test_known{sy}.jsonl') for sy in ('19','25')}
M.update({(sy,'180'):meta(f'r19/prompts/test_x{sy}.jsonl') for sy in ('19','25')})
bad=[0,0,0]
def rd(f,m):
    out={}
    for r in json.load(open(f)):
        x=m[int(r['sample_idx'])]; t=r['raw_output'].replace('\\_','_'); g=SC.search(t); h=HY.search(t)
        bad[0]+=1; bad[1]+=(g is None); bad[2]+=(h is None)
        out[x['fixture_id']]=(1.0 if g and f"{int(g[1])}-{int(g[2])}"==x['score'] else 0.0,x['home_team'],x['away_team'])
    return out
def path(tag,a,s,sy,part):
    c=ARMS[a]; t=f'test_known{sy}' if part=='200' else f'test_x{sy}'
    if a[1]=='F': return RR/'r21/results'/tag/f'{c}_s{s}__{t}.json'
    if part=='200':
        q=RR/'r13d/results'/tag/f'{c}_s{s}__{t}.json'
        if q.exists(): return q
    return RR/'r19/results'/tag/f'{c}_s{s}__{t}.json'
def load(tag,parts=('200','180')):
    D={}
    for sy in ('19','25'):
        for a in ARMS:
            for s in SEEDS:
                d={}
                for p in parts: d.update(rd(path(tag,a,s,sy,p),M[sy,p]))
                D[sy,a,s]=d
    return D
W={'P':{'KR':1,'KF':-1,'AR':-1,'AF':1},'GK':{'KR':1,'KF':-1},'GA':{'AR':1,'AF':-1},'IR':{'KR':1,'AR':-1},'IF':{'KF':1,'AF':-1}}
def est(D,w):
    tot=0; vd=0; vi=0; vs=0; va=[]
    arms=list(w)
    for sy,sn in (('19',1),('25',-1)):
        ids=sorted(D[sy,'KR',42]); n=len(ids)
        cl=[set(D[sy,'KR',42][m][1:]) for m in ids]
        e=np.zeros(n)
        for a in arms:
            e+=w[a]*np.array([[D[sy,a,s][m][0] for m in ids] for s in SEEDS]).mean(0)
        tot+=sn*e.mean(); r=e-e.mean()
        sh=np.array([[bool(cl[i]&cl[j]) for j in range(n)] for i in range(n)])
        vd+=float((np.outer(r,r)*sh).sum())/n**2; vi+=float((r**2).sum())/n**2
    for a in arms:
        sv=[sum(sn*np.mean([D[sy,a,s][m][0] for m in D[sy,'KR',42]]) for sy,sn in (('19',1),('25',-1))) for s in SEEDS]
        x=np.var(sv,ddof=1)/3; vs+=x; va.append(x)
    vc=max(vd,vi); v=vc+vs
    df=v**2/(vc**2/19+sum(x**2/2 for x in va)) if v>0 else 19
    se=math.sqrt(v); t=stats.t.ppf(.975,df); p=2*stats.t.sf(abs(tot)/se,df)
    return 100*tot,100*(tot-t*se),100*(tot+t*se),p,df,100*math.sqrt(max(vd,0)),100*math.sqrt(vi),100*math.sqrt(vs)
def pig(D,w,B=10000,seed=7):
    rng=np.random.default_rng(seed); arms=list(w); data={}
    clubs={}
    for sy in ('19','25'):
        ids=sorted(D[sy,'KR',42]); names=sorted({c for m in ids for c in D[sy,'KR',42][m][1:]})
        ix={c:i for i,c in enumerate(names)}
        h=np.array([ix[D[sy,'KR',42][m][1]] for m in ids]); a_=np.array([ix[D[sy,'KR',42][m][2]] for m in ids])
        data[sy]=(h,a_,{a:np.array([[D[sy,a,s][m][0] for m in ids] for s in SEEDS]) for a in arms},len(names))
    out=np.zeros(B)
    for b in range(B):
        pick={a:rng.integers(0,3,3) for a in arms}; tot=0
        for sy,sn in (('19',1),('25',-1)):
            h,a_,X,k=data[sy]; cnt=rng.multinomial(k,[1/k]*k).astype(float); wt=cnt[h]*cnt[a_]
            if wt.sum()==0: continue
            e=sum(w[a]*X[a][pick[a]].mean(0) for a in arms); tot+=sn*(e*wt).sum()/wt.sum()
        out[b]=tot
    return 100*np.percentile(out,2.5),100*np.percentile(out,97.5)
print('=== Fake pools: same matches, same result, score differs')
for arm,real_c in (('known','big_known'),('after','big_after')):
    fk=[json.loads(l) for l in open(RR/f'r21/prompts/train_big_{arm}_fake.jsonl')]
    print(arm,'rows',len(fk),'keys',sorted(fk[0])[:6])
res={}
for tag in TAGS:
    D=load(tag); res[tag]={}
    print('===',tag,'matches',len(D['19','KR',42]),len(D['25','KR',42]),'clubs',len({c for m in D['19','KR',42].values() for c in m[1:]}))
    for a in ARMS:
        print(' ',a,*(f"{sy}: "+' '.join(f"{100*np.mean([v[0] for v in D[sy,a,s].values()]):.1f}" for s in SEEDS) for sy in ('19','25')))
    for k,w in W.items():
        r=est(D,w); lo,hi=pig(D,w,B=4000 if k!='P' else 10000)
        res[tag][k]=r
        print(f"  {k}: {r[0]:+.1f} club_t [{r[1]:+.1f},{r[2]:+.1f}] p={r[3]:.5f} df={r[4]:.1f} | SE dyadic {r[5]:.2f} indep {r[6]:.2f} seed {r[7]:.2f} | pigeonhole [{lo:+.1f},{hi:+.1f}]")
ps=sorted((res[t]['P'][3],t) for t in TAGS)
print('Holm on P:',[(t,round(min(1,p*(3-i)),5)) for i,(p,t) in enumerate(ps)])
print('answers',bad[0],'unread with dashes allowed',bad[1],'unread hyphen only',bad[2])
for part in ('200','180'):
    print('--- part',part)
    for tag in TAGS:
        D=load(tag,(part,)); r=est(D,W['P']); print(' ',tag,f"P {r[0]:+.1f} [{r[1]:+.1f},{r[2]:+.1f}]")
print('=== Fake pools against real pools, row by row')
CANDS={'known':['train_big_known.jsonl','train_big_known_real.jsonl'],'after':['train_big_after.jsonl','train_big_after_real.jsonl']}
SL=re.compile(r'Score:\s*\**\s*(\d+)\s*-\s*(\d+)')
for arm,names in CANDS.items():
    real=None
    for n in names:
        q=sorted(RR.glob('**/'+n))
        if q: real=q[0]; break
    if real is None:
        print(arm,'real training file not on this machine'); continue
    R=[json.loads(l) for l in open(real)]; F=[json.loads(l) for l in open(RR/f'r21/prompts/train_big_{arm}_fake.jsonl')]
    same_user=same_res=diff=other=0
    for a,b in zip(R,F):
        ua=[m['content'] for m in a['messages'] if m['role']!='assistant']; ub=[m['content'] for m in b['messages'] if m['role']!='assistant']
        same_user+=ua==ub
        x=[m['content'] for m in a['messages'] if m['role']=='assistant'][0]; y=[m['content'] for m in b['messages'] if m['role']=='assistant'][0]
        g=SL.search(x); h=SL.search(y)
        ga,gb=int(g[1]),int(g[2]); ha,hb=int(h[1]),int(h[2])
        same_res+=(ga>gb)-(ga<gb)==(ha>hb)-(ha<hb); diff+=(ga,gb)!=(ha,hb)
        other+=SL.sub('',x)==SL.sub('',y)
    print(arm,real.relative_to(RR),'rows',len(R),len(F),'prompt same',same_user,'result same',same_res,'score differs',diff,'rest of answer same',other)
