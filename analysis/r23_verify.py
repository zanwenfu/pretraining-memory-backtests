# Independent read of round 23 from copied outputs and trainer logs; shares no code with the analyst's round 23 scripts.
import json,re,sys,glob,os,collections
import numpy as np
RR=os.path.join(os.path.dirname(os.path.abspath(__file__)),'..','rerun')
R=os.path.join(RR,'r23')
D=os.path.join(RR,'r23/results')
SC=re.compile(r'Score:\s*\**\s*(\d+)\s*-\s*(\d+)')
logs={os.path.basename(os.path.dirname(p)) or p:p for p in glob.glob(os.path.join(R,'training','**','trainer_log.json'),recursive=True)}
for r,p in sorted(logs.items()):
    d=json.load(open(p)); k=[a for x in d for a in x if 'reward' in a and a.endswith('mean')][:1]
    rw=[x[k[0]] for x in d if k and k[0] in x]
    if rw: print(r,'steps',len(rw),'rise %+.3f'%(np.mean(rw[-24:])-np.mean(rw[:24])))
M={t:[json.loads(l)['metadata'] for l in open(os.path.join(RR,f'r7f2/prompts/{t}.jsonl'))] for t in ('test_known19','test_known25','test_known19_mask','test_known25_mask')}
def ex(f,t):
    d=json.load(open(f)); h=0; top=collections.Counter()
    for x in d:
        g=SC.search(x['raw_output']); m=M[t][int(x['sample_idx'])]
        h+=bool(g) and f"{int(g[1])}-{int(g[2])}"==m['score']; top[(g[1],g[2]) if g else None]+=1
    return 100*h/len(d),100*top.most_common(1)[0][1]/len(d)
base={t:ex(os.path.join(RR,f'r9r/results/base__{t}.json'),t)[0] for t in M}
nb=(base['test_known19']-base['test_known19_mask'])-(base['test_known25']-base['test_known25_mask'])
print('untrained net unlock %+.1f'%nb)
for r in ('A_s42','A_s43','A_s44','B_s42','B_s43','B_s44'):
    e={}
    for t in M:
        f=os.path.join(D,f'{r}__{t}.json')
        if os.path.exists(f): e[t]=ex(f,t)
    s=' | '.join(f"{t}: {v[0]:.1f} top {v[1]:.0f}%" for t,v in e.items())
    nu=((e['test_known19'][0]-e['test_known19_mask'][0])-(e['test_known25'][0]-e['test_known25_mask'][0])-nb) if len(e)==4 else None
    print(r,s,'| net unlock minus untrained',('%+.1f'%nu) if nu is not None else 'n/a')
