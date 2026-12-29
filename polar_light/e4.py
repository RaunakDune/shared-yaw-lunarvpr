"""Diagnosis 4: near or far?   python e4.py
Simulated panoramas and documentation photographs of the development and calibration ground, with parts of every picture painted in one gray:
all       the picture
far       sky, skyline and the 60 rows of ground below it
near      only the ground more than 60 rows below the skyline"""
from nets_pl import *
import json,time
B=Bank();t0=time.time();res={}
def load(m,blocks):
    D=G2/f'data_{m}';out={}
    for b in blocks:
        n=len(np.load(D/f'query/sites{b}.npz')['sites']);v=[]
        for j in range(n):
            w=[]
            for d,f in (('query',f'obs{b}_{j}'),('map',f'ref{b}_{j}')):
                I=np.stack([cv2.imread(str(p),0) for p in sorted((D/d/'frames').glob(f'{b}_{j}_*.jpg'),key=lambda p:int(p.stem.split('_')[2]))]);t=np.load(D/d/f'{f}.npz')['true'];w.append((I,t))
            v.append(w)
        out[b]=v
    return out
def part(I,t,how):
    if how=='all':return I
    x=18+5*np.arange(96);o=I.copy();r=np.arange(512)[:,None]
    for i in range(len(I)):
        line=np.interp(np.arange(512),x,np.where(t[i]<0,-1000,t[i]));far=r<line[None]+60;g=I[i][~(r<line[None])];lev=int(np.median(g)) if g.size>100 else 100;o[i][~far if how=='far' else far]=lev
    return o
for m,bl in (('panorama',['701','704','711','713','741','743','751','753']),('documents',['701','704','711','713','741','743','751','753'])):
    X=load(m,bl)
    for how in ('all','far','near'):
        P={b:[(part(*q,how),part(*r_,how)) for q,r_ in v] for b,v in X.items()}
        for n,s in (('pub',322),('ft2',322),('C',322)):h=sim_score(B.mix(n,1),P,s);res[f'{m}|{how}|{n}']=float(h.mean());print(m,how,n,'%.0f of %d, %.0f%%'%(h.sum(),len(h),100*h.mean()),round(time.time()-t0),flush=True);json.dump(res,open('data/e4.json','w'))
