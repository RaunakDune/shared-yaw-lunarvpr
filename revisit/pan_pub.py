"""After the test: the same comparison with SALAD as published, by rank only.   GALATEA=repository python pan_pub.py      reads panoramas.csv, writes panoramas_published.csv
Score of a station: the largest mean cosine of the six new photographs to any other panorama there."""
import sys,os,csv,json
from pathlib import Path
import numpy as np,torch
HERE=Path(__file__).resolve().parent;sys.path.insert(0,os.environ['GALATEA']+'/src');import nets
torch.set_grad_enabled(False);D=HERE/'data/film';K=[p.stem for p in sorted(D.glob('*.npy')) if p.stem!='doc'];V={}
for name,side in (('published',322),('tuned',224)):
    net=nets.DinoSalad().cuda()
    if name=='tuned':net.load_state_dict(torch.load(HERE/'salad_ft2.pt'),strict=False)
    V[name]={k:(lambda I:torch.cat([net(nets.to_rgb_tensor(list(I[i:i+32]),(side,side)).cuda()) for i in range(0,len(I),32)]).float())(np.load(D/f'{k}.npy')) for k in K}
R=list(csv.DictReader(open(HERE/'panoramas.csv')));tag=lambda r:f"known{r['mission']}_{r['panorama']}" if r['set']=='known' else f"new_{r['panorama']}";at={(r['mission'],tag(r)):r['station'] for r in R};pick=lambda n,k=6:np.arange(n) if k>=n else np.unique(np.rint(np.arange(k)*n/k).astype(int));out=[]
for r in R:
    t=tag(r);o=dict(r)
    for name in V:
        S={};q=V[name][t][pick(len(V[name][t]))]
        for (m,k),s in at.items():
            if m==r['mission'] and k!=t:S[s]=max(S.get(s,-9),float((q@V[name][k].T).amax(1).mean()))
        o[f'rank_{name}']=1+sum(v>S.get(r['station'],-9) for v in S.values()) if r['station'] in S else 0;o['stations_with_old']=len(S)
    out.append(o)
with open(HERE/'panoramas_published.csv','w',newline='') as f:w=csv.DictWriter(f,out[0]);w.writeheader();w.writerows(out)
k=[o for o in out if o['rank_published']]
print(len(k),'panoramas with another one at their station, first of %.1f stations on average:'%np.mean([o['stations_with_old'] for o in k]),{n:sum(o[f'rank_{n}']==1 for o in k) for n in V},'chance %.1f'%sum(1/o['stations_with_old'] for o in k));z=[o for o in k if float(o['sun_change'])>3];print('Sun changed:',len(z),{n:sum(o[f'rank_{n}']==1 for o in z) for n in V})
