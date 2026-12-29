"""Image scores on laboratory photographs of polar light.   GALATEA=repository python lab.py describe OUT WEIGHTS        writes data/lab_OUT.npz
   python lab.py score        writes data/cases_lab.csv
The POLAR stereo dataset (Wong and others 2017) shows twelve sandboxes with rocks and craters under one low lamp in a dark room. Every sandbox is a place. An old or new visit is one camera position and one lamp direction: three squares of the left and three of the right camera (lab_crop.py). The heading of a visit is unknown and gets an even prior, so only the images decide. There is no map and no skyline.
  light     new visit from the same position with the lamp in another direction, 24 combinations
  side      new visit from the other position, 90 degrees around the sandbox, with the same or another direction of the lamp, 32 combinations"""
import sys,os
from pathlib import Path
H=Path(__file__).resolve().parent;MODE=sys.argv[1];T=[f'{i:02d}' for i in range(1,13)];SUN=('030','180','270','350')
if MODE=='describe':
    sys.path.insert(0,str(Path(os.environ.get('GALATEA2',H.parent/'galatea2')).resolve()));from describe import *
    OUT,W=sys.argv[2:4];net=network(W);r={}
    for t in T:
        for p in 'AC':
            for s in SUN:q,w=see(net,np.stack([cv2.imread(str(H/f'lab/{t}_{p}_{s}_{c}_{k}.jpg'),0) for c in 'LR' for k in range(3)]));r[f'{t}{p}{s}']=q.cpu().numpy().astype('f4');r[f'{t}{p}{s}w']=w.cpu().numpy()
    np.savez_compressed(H/f'data/lab_{OUT}.npz',**r);print(OUT,len(r)//2,'visits')
else:
    import json,csv,numpy as np
    sys.argv=['cautious.py','none'];from cautious import elsewhere,growth,whether,old,right,surprise,G2
    R=[np.load(H/f'data/lab_{n}.npz') for n in ('A','C')];OLD=old(json.loads((G2/'galatea2.json').read_text())['documents']);NEW=json.loads((H/'cautious.json').read_text())['documents'];rows=[]
    cos=lambda a,b:np.mean([r[a]@r[b].T for r in R],0).max(1);weight=lambda a:np.mean([r[a+'w'] for r in R],0)
    def score(m,w,L,i,M):n=len(i);x=L['a']*(m[:,i]-L['b']-L['l']*m[M][:,i].mean(0))*w[i];q=L['q'];return whether((growth(n,L)*(np.logaddexp(x+np.log(1-q),np.log(q)) if q else x).sum(1))[None],M,L)[0]
    V={'light':[(p,a,p,b) for p in 'AC' for a in SUN for b in SUN if a!=b],'side':[(p,a,q,b) for p,q in ('AC','CA') for a in SUN for b in SUN]}
    for name,L in V.items():
        for p,a,q,b in L:
            for j in range(12):
                m=np.stack([cos(f'{T[j]}{q}{b}',f'{t}{p}{a}') for t in T]);w=weight(f'{T[j]}{q}{b}')
                for v,S in (('one',[[k] for k in range(6)]),('three',[[0,1,2],[3,4,5]]),('six',[list(range(6))])):
                    d=dict(test=name,old=p+a,new=q+b,place=j,photographs=v)
                    for k,law in (('old',OLD),('new',NEW)):
                        M=np.ones(12,bool);G=np.arange(12)!=j;x,z=(np.stack([score(m,w,law,np.array(i),q_) for i in S]) for q_ in (M,G));d.update({'hit '+k:np.mean([right(y,j) for y in x]),'bits '+k:round(float(np.mean([surprise(y,j) for y in x])),4),'open '+k:round(elsewhere(x,M,j)[0],4),'elsewhere '+k:round(elsewhere(x,M,j)[1],5),'gone '+k:round(elsewhere(z,G,j)[0],4),'elsewhere gone '+k:round(elsewhere(z,G,j)[1],5)})
                    rows.append(d)
    with open(H/'data/cases_lab.csv','w',newline='') as f:o=csv.DictWriter(f,rows[0]);o.writeheader();o.writerows(rows)
    print(len(rows),'rows')
