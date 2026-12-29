"""Networks on Curiosity's returns without any training on Mars.   GALATEA=repository python score.py describe OUT WEIGHTS PICTURES | score | sky PICTURES
describe: descriptors and weights of all photographs of frames.json. score: every return against its eleven old panoramas, writes score.txt. sky: skyline program and sky rule of Galatea2 on every 40th photograph, writes sky.jpg and sky.txt
Six photographs of the new panorama, evenly spaced. A place scores the weighted mean over them of the largest cosine to its old photographs, all of them, or only those that look within 45 degrees of the same direction (the rover knows its heading)."""
import sys,os,json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;MODE=sys.argv[1];FR=json.loads((H/os.environ.get("FRAMES","frames.json")).read_text());P=json.loads((H/"pairs.json").read_text())
if MODE=='describe':
    OUT,W,D=sys.argv[2],sys.argv[3],Path(sys.argv[4]).resolve();sys.argv=['describe.py',OUT,W];sys.path.insert(0,str(Path(os.environ.get('GALATEA2',H.parent/'galatea2')).resolve()));from describe import *
    net=network(W);r={}
    for k,v in FR.items():q,w=see(net,np.stack([cv2.imread(str(D/f'{x[0]}.jpg'),0) for x in v]));r[k]=q.cpu().numpy().astype('f4');r[k+'w']=w.cpu().numpy();r[k+'a']=np.array([x[2] for x in v])
    np.savez(H/f'{OUT}.npz',**r);print(OUT,len(FR),'panoramas')
if MODE=='score':
    out=[];say=lambda s:(print(s),out.append(s));pick=lambda n,k:np.unique(np.rint(np.arange(k)*n/k).astype(int));rng=np.random.default_rng(5);keep={}
    say(f'{len(P)} returns, {len(FR)} panoramas, {sum(map(len,FR.values()))} photographs. Ten wrong places each, at least 100 m away. Chance 9%.')
    for name,N in (('SALAD as published',('pub',)),('network of ../revisit',('ft2',)),('Galatea2, both networks',('A','C'))):
        R=[np.load(H/f'{n}.npz') for n in N];say(name)
        for head in (0,1):
            for k in (1,6,99):
                h=[]
                for p in P:
                    q=str(p['new']);n=len(FR[q]);S=[np.arange(n)] if k>=n else [pick(n,k)] if k==6 else [[i] for i in range(n)];M=[]
                    for o in (p['old'],*p['others']):
                        c=np.mean([r[q]@r[str(o)].T for r in R],0)
                        if head:d=np.abs((R[0][q+'a'][:,None]-R[0][str(o)+'a'][None]+180)%360-180);c=np.where(d<=45,c,-1.)
                        M.append(c.max(1))
                    M=np.array(M);w=np.mean([r[q+'w'] for r in R],0) if N[0]=='A' else np.ones(n);h.append(np.mean([(M[:,i]*w[i]).mean(1).argmax()==0 for i in S]))
                h=np.array(h);b=h[rng.integers(0,len(h),(20000,len(h)))].mean(1);keep[name,head,k]=h;say('   heading %-7s %-4s photographs: %5.1f of %d, %.0f%% [%.0f, %.0f]'%('known' if head else 'unknown',{1:'one',6:'six',99:'all'}[k],h.sum(),len(h),100*h.mean(),*100*np.percentile(b,[2.5,97.5])))
    a,b=keep['Galatea2, both networks',0,6],keep['SALAD as published',0,6];d=a-b;s=d[rng.integers(0,len(d),(20000,len(d)))].mean(1);say('Galatea2 less SALAD as published, six photographs, heading unknown: %+.0f points [%.0f, %.0f]'%(100*d.mean(),*100*np.percentile(s,[2.5,97.5])))
    R=[np.load(H/f'{n}.npz') for n in ('A','C')];say('largest cosine of a new photograph with the old ones of a wrong place, mean: %.3f'%np.mean([np.mean([r[str(p["new"])]@r[str(o)].T for r in R],0).max(1).mean() for p in P for o in p['others']]));(H/'score.txt').write_text('\n'.join(out)+'\n')
