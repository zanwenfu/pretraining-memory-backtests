# Independent recomputation of round 19 headline points from raw outputs; shares no code with analysis/r19_s.py.
import json,re,math,itertools
from pathlib import Path
import numpy as np
RR=Path(__file__).resolve().parents[1]/'rerun'
SC=re.compile(r'Score:\s*\**\s*(\d+)\s*-\s*(\d+)')
def meta(p):
    return [json.loads(l)['metadata'] for l in open(RR/p)]
def hits(f,prompts):
    m=meta(prompts); out={}
    for r in json.load(open(f)):
        x=m[int(r['sample_idx'])]; g=SC.search(r['raw_output'].replace('\\_','_'))
        out[x['fixture_id']]=(1.0 if g and f"{int(g[1])}-{int(g[2])}"==x['score'] else 0.0, x['home_team'],x['away_team'])
    return out
# prompts disjoint and complete
for sy,season in (('19',2019),('25',2025)):
    a=meta(f'r7f2/prompts/test_known{sy}.jsonl'); b=meta(f'r19/prompts/test_x{sy}.jsonl')
    ia={x['fixture_id'] for x in a}; ib={x['fixture_id'] for x in b}
    print(sy,'200:',len(ia),'180:',len(ib),'overlap',len(ia&ib),'seasons',{x['season'] for x in a+b},'leagues',{x['league'] for x in a+b},'clubs',len({x['home_team'] for x in a+b}), 'anon', sum(bool(x['anonymized']) for x in a+b))
def r13(tag,c,t,s):
    for p in (RR/'r13d'/'results'/tag).glob(f'{c}_s{s}__{t}.json'): return p
    return None
def inflation(tag,seeds=(42,43,44,45,46),part='380'):
    per=[]; keep={}
    for sy in ('19','25'):
        for c in ('big_known_real','big_after_real'):
            for s in seeds:
                d={}
                if part!='180':
                    f=r13(tag,c,f'test_known{sy}',s) or RR/'r19/results'/tag/f'{c}_s{s}__test_known{sy}.json'
                    d.update(hits(f,f'r7f2/prompts/test_known{sy}.jsonl'))
                if part!='200':
                    d.update(hits(RR/'r19/results'/tag/f'{c}_s{s}__test_x{sy}.json',f'r19/prompts/test_x{sy}.jsonl'))
                keep[sy,c,s]=d
    res={}
    tot=0; v=0
    seed_vals=np.zeros(len(seeds))
    for sy,sign in (('19',1),('25',-1)):
        ks=sorted(keep[sy,'big_known_real',seeds[0]])
        k=np.array([[keep[sy,'big_known_real',s][m][0] for m in ks] for s in seeds]).mean(0)
        a=np.array([[keep[sy,'big_after_real',s][m][0] for m in ks] for s in seeds]).mean(0)
        e=k-a; tot+=sign*e.mean()
        # dyadic variance by club
        r=e-e.mean(); cl=[(keep[sy,'big_known_real',seeds[0]][m][1],keep[sy,'big_known_real',seeds[0]][m][2]) for m in ks]
        n=len(ks); sh=np.zeros((n,n),bool)
        for i in range(n):
            for j in range(n):
                sh[i,j]=bool(set(cl[i])&set(cl[j]))
        v+=float((np.outer(r,r)*sh).sum())/n**2
    return 100*tot,100*math.sqrt(max(v,0))
for tag in ('l31i','g3i','mi'):
    for part in ('380','180','200'):
        print(tag,part,'inflation %.1f, club SE %.1f'%inflation(tag,part=part))

# ---- club bootstrap (pigeonhole: clubs resampled, a match weighted by the product of its clubs' draws; seeds resampled per arm)
print('--- pigeonhole bootstrap, 380 matches, five seeds')
rng=np.random.default_rng(1)
def pig(tag,B=4000,seeds=(42,43,44,45,46)):
    data={}
    for sy in ('19','25'):
        mats={}
        for c in ('big_known_real','big_after_real'):
            rows=[]
            for s in seeds:
                f=r13(tag,c,f'test_known{sy}',s) or RR/'r19/results'/tag/f'{c}_s{s}__test_known{sy}.json'
                d=hits(f,f'r7f2/prompts/test_known{sy}.jsonl'); d.update(hits(RR/'r19/results'/tag/f'{c}_s{s}__test_x{sy}.json',f'r19/prompts/test_x{sy}.jsonl')); rows.append(d)
            ks=sorted(rows[0]); mats[c]=np.array([[r[k][0] for k in ks] for r in rows])
        clubs=sorted({x for k in ks for x in rows[0][k][1:]}); ix={c:i for i,c in enumerate(clubs)}
        h=np.array([ix[rows[0][k][1]] for k in ks]); a=np.array([ix[rows[0][k][2]] for k in ks])
        data[sy]=(mats,h,a,len(clubs))
    out=[]
    for b in range(B):
        t=0
        for sy,sign in (('19',1),('25',-1)):
            mats,h,a,nc=data[sy]
            w=np.bincount(rng.integers(0,nc,nc),minlength=nc).astype(float); W=w[h]*w[a]
            sk=rng.integers(0,5,5); sa=rng.integers(0,5,5)
            e=mats['big_known_real'][sk].mean(0)-mats['big_after_real'][sa].mean(0)
            if W.sum()==0: continue
            t+=sign*(W*e).sum()/W.sum()
        out.append(100*t)
    o=np.array(out); return o.mean(),o.std(ddof=1),np.percentile(o,[2.5,97.5]),(o<=0).mean()
res={}
for tag in ('l31i','g3i','mi'):
    m,s,ci,pz=pig(tag); res[tag]=pz
    print(tag,'boot mean %.1f SE %.1f 95%% [%.1f, %.1f] share<=0 %.4f'%(m,s,ci[0],ci[1],pz))

# ---- item 1
print('--- item 1, 2019-20 shown, five seeds')
R=RR/'r19/results'
new={}
for tag in ('l31i','l3i','mi','g2i','g3i'):
    rv=[np.mean([v[0] for v in hits(R/tag/f'l224_real_s{s}__test_known19.json','r7f2/prompts/test_known19.jsonl').values()]) for s in (42,43,44,45,46)]
    fv=[np.mean([v[0] for v in hits(R/tag/f'l224_fake_s{s}__test_known19.json','r7f2/prompts/test_known19.jsonl').values()]) for s in (42,43,44,45,46)]
    new[tag]=(100*np.mean(rv),100*np.mean(fv)); print(tag,'real %.1f fake %.1f'%new[tag])
d=('l3i','mi','g2i','g3i'); print('pooled four: real %.1f fake %.1f'%(np.mean([new[t][0] for t in d]),np.mean([new[t][1] for t in d])))

# ---- item 4: League Two draws, net unlock
print('--- item 4, League Two draws, seed 42')
def ex(tag,c,t):
    return 100*np.mean([v[0] for v in hits(R/tag/f'{c}_s42__{t}.json',f'r7f2/prompts/{t}.jsonl').values()])
for tag in ('l31i','mi','g2i'):
    e=[];u=[]
    for dr in range(1,6):
        c=f'rd_lt_{dr}_real'
        a,b,x,y=ex(tag,c,'test_known19'),ex(tag,c,'test_known19_mask'),ex(tag,c,'test_known25'),ex(tag,c,'test_known25_mask')
        e.append(a);u.append((a-b)-(x-y))
    print(tag,'exact',[round(v,1) for v in e],'mean %.1f'%np.mean(e),'net unlock mean %.1f'%np.mean(u))
