"""Post hoc positive control. Cross-light retrieval within the rendered galleries."""
from learn import *
import csv
rows=[]
for m in [1,3,5,7,15,16,17]:
    X,cls,T=arrays(m)
    n=len(T)
    features=dict(dino=unit(cls[:n]),mean=unit(X[:n].mean((1,2))))
    for name in ['netvlad','plain','terrain']:
        head=Head(name).to(dev)
        head.load_state_dict(torch.load(name+'.pt',weights_only=True))
        with torch.no_grad():features[name]=head.eval()(X[:n])[0]
    for name,z in features.items():
        sim=z[::2]@z[1::2].T
        idx=torch.arange(len(sim),device=dev)
        pred=torch.cat([sim.argmax(0),sim.argmax(1)])
        y=idx.repeat(2)
        rows.append(dict(region=m,method=name,n=n,cell=int((pred==y).sum()),
                         station=int((pred//24==y//24).sum())))
with open('lighting.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
