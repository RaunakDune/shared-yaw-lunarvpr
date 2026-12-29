"""Simulated tests after the freeze, images alone.   python test_pl.py NAME=FILE:SIDE[+...]
near        new/ of ground_pl.py: hits of every group, pair of lights and place
documents, panorama   the 66 stations of ../cautious/polar, right first choices from six photographs, 40 random choices of six and all
Writes data/test_{NAME}.npz"""
import sys;AR=sys.argv[1:];sys.argv=['judge.py']
from judge import *
V=near(H/'new');bl=['951','952','953','954','955','956'];G={m:places(H.parent/f'cautious/polar/data_{m}',bl) for m in ('documents','panorama')};bank=Bank()
for x in AR:
    n,N=parse(x);t=time.time();DD={g:[] for g in V};WW={g:[] for g in V};SS={m:{} for m in G};out={}
    for p,a,side in N:
        net=bank.mix(p if p in ('pub','ft2','A','C') else str(H/p),a)
        for g,(I,_,_) in V.items():D,w=near_describe(net,I,side);DD[g].append(D);WW[g].append(w)
        for m,P in G.items():
            for b,v in P.items():
                R=[see(net,r,side)[0] for _,r in v]
                for j,(q,_) in enumerate(v):Q,w=see(net,q,side);SS[m].setdefault((b,j),[]).append(([(Q@r.T) for r in R],w))
    for g in V:
        h=near_score(DD[g],WW[g]);out[f'near_{g}_light']=h['light'];out[f'near_{g}_side']=h['side']
    for m in G:
        for (b,j),v in SS[m].items():
            c=torch.stack([sum(z).amax(1)/len(v) for z in zip(*[s for s,_ in v])]);w=sum(w for _,w in v)/len(v);k=c.shape[1];rng=np.random.default_rng([9,int(b),j]);S=[np.sort(rng.choice(k,min(6,k),replace=False)) for _ in range(40)];s=(c*w).cpu().numpy();out[f'{m}_{b}_{j}']=np.array([float(np.mean([s[:,i].mean(1).argmax()==j for i in S])),float(s.mean(1).argmax()==j)])
    np.savez(H/f'data/test_{n}.npz',**out);print(n,'near light %.1f side %.1f'%tuple(100*np.mean([out[f'near_{g}_{t}'].mean() for g in V]) for t in ('light','side')),*['%s six %.1f all %.1f'%(m,*(100*np.mean([v for k,v in out.items() if k.startswith(m)],0))) for m in G],round(time.time()-t),'s',flush=True)
