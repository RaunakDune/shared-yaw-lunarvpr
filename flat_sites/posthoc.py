"""Added after the freeze: how far measured skylines are from the map at the true site, on simulation and on film.
   MEASURED_FOCAL=... STUDIES=... python posthoc.py       Best position, heading and tilt at the true site come from the frozen matcher. Residuals are after the tilt of each view."""
import csv
from apollo import *
BINS=[0,150,400,1000,3000,1e6]
def residuals(h,d,y,m,g,s0):
    """h, d of the best position, y, m (V,A) of the main group, joint heading s0: robust SD in degrees by range, all columns pooled over views."""
    main=max(np.unique(g),key=lambda q:m[g==q].sum());v=[i for i in np.flatnonzero(g==main) if m[i].sum()>20];R=[]
    for i in v:
        a=np.flatnonzero(m[i]);best=None
        for o in range(-10,11):
            j=(a+s0+o)%A;B=np.c_[np.cos(np.deg2rad(j/2)),np.sin(np.deg2rad(j/2))];r=y[i,a]-h[j];w=np.ones(len(a))
            for _ in range(5):t=np.linalg.lstsq(B*w[:,None],r*w,rcond=None)[0];e=r-B@t;w=1/np.sqrt(np.maximum(abs(e),.02))
            c=np.median(abs(e))
            if best is None or c<best[0]:best=(c,e,d[j])
        R.append(np.c_[best[1],best[2]])
    return np.concatenate(R) if R else np.zeros((0,2)),[1.48*np.median(abs(r[:,0])) for r in R]
def study(h,d,y,k,g,n,true):
    z,info=locate(h,d,y,k,g,q,n);c=true*len(P)+int(info['position'][true]);return residuals(h[c].cpu().numpy(),d[c].cpu().numpy(),y,k,g,int(round(info['heading'][true]*2)))
def row(name,X):
    R=np.concatenate([x[0] for x in X]);v=np.concatenate([x[1] for x in X]);f=lambda e:round(float(1.48*np.median(abs(e))),3) if len(e)>200 else ''
    r=dict(film=name,panoramas=len(X),views=len(v),view_median=round(float(np.median(v)),3),view_90=round(float(np.percentile(v,90)),3),**{f'range_{int(a)}_{int(b)}':f(R[(R[:,1]>=a)&(R[:,1]<b),0]) for a,b in zip(BINS,BINS[1:])},beyond_half_degree=round(float((abs(R[:,0])>.5).mean()),3));print(r,flush=True);return r
if __name__=='__main__':
    out=[]
    for arm in ('obs','gear'):
        X=[]
        for reg in (11,12,13,14):
            D,S,U=load(reg);h,d=banks(U,S,['search'])['search']
            for j in range(11):o=np.load(HERE/f'data/{arm}{reg}_{j}.npz');X.append(study(h,d,*stitch(o['edge'],600.,o['R_clean'],o['group_clean']),11,j))
        out.append(row({'obs':'simulation, terrain only','gear':'simulation, equipment in view'}[arm],X))
    for which,ms in (('new',(11,12,14)),('known',(15,16,17))):
        for m in ms:
            D=np.load(HERE/f'apollo/ground{m}.npz');U=Surface(D['ground'],float(D['cell']),D['far'],120.,dev);names=[str(n) for n in D['name']];X=[];seen=set()
            for _,part,i,f,cand,true in [j for j in jobs(which) if j[0]==m]:
                if f in seen:continue
                seen.add(f);o=np.load(HERE/f'film/{f}.npz');h,d=U.skyline(np.array(D['site'][names.index(cand[true])])[None]+P,eye=1.55,rad=RA);X.append(study(h,d,*stitch(o['edge'],o['f'],o['R_clean'],o['group_clean']),1,0))
            out.append(row(f'Apollo {m}',X))
    with open(HERE/'residuals.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
