"""Post hoc. Disagreement between linked skyline poses at the true Apollo station, before and after ring scaling. python link_disagreement.py"""
from loop_closure import *
def go(a):
    m,i,s=a;bank,rows=inputs(m);r=rows[i];t=r['station'];ix=np.flatnonzero(r['V']);pr,f=scores(bank[[t]],r);o=[]
    B=[np.unravel_index(f[v,0].argmax(),f[v,0].shape) for v in range(len(ix))];sc=[f[v,0].max() for v in range(len(ix))]
    R=[rotation([k[0]*.5,pr[v,0,k[0],0]+(k[1]-3)*.3,pr[v,0,k[0],1]+(k[2]-3)*.6]) for v,k in enumerate(B)]
    for c,s_ in enumerate([0.,s]):
        LINK['mu']=.012 if c==0 else 0.;L=motion(dict(r,L=correct(r['L'],s_)),'dense');h=len(L[0])//2
        for v in range(len(ix)-1):
            ij=(v+1)*v//2+v
            if L[1][:,ij].mean()>.5:continue
            d=np.rad2deg(log(R[v]@L[4][h,ij]@R[v+1].T))   # world frame: vertical is y
            fw=R[v][:,2];hz=np.array([fw[0],0,fw[2]]);hz/=np.linalg.norm(hz);x=np.array([hz[2],0,-hz[0]]);sg=np.sign(np.arctan2(L[4][h,ij][0,2],L[4][h,ij][2,2]))
            o.append([m,c,min(sc[v],sc[v+1]),np.linalg.norm(d),d[1]*sg,d@x,d@hz,L[3][h,ij,0],np.rad2deg(np.linalg.norm(log(L[4][h,ij])))])
    return o
if __name__=='__main__':
    J=[]
    for m in (15,16,17):
        _,rows=inputs(m);n=np.load(REPO/f'verify/rotation_t{m}.npz')['lengths'];S=[closing_scale(r['L'],int(k)) for r,k in zip(rows,n)];med=float(np.median([s for s in S if s is not None]));J+=[(m,i,med if s is None else s) for i,s in enumerate(S)]
    with Pool(26) as p:a=np.array([x for v in p.map(go,J,chunksize=1) for x in v])
    for c in (0,1):
        for m in (15,16,17):
            x=a[(a[:,0]==m)&(a[:,1]==c)];g=x[(x[:,2]>27)&(x[:,3]<25)]
            print(['as measured','loop scaled'][c],m,'pairs',len(x),'both views >27',(x[:,2]>27).sum(),'and within 25 deg',len(g),'| median excess turn %.1f, across-axis (pitch) %.1f, along view (roll) %.1f | total median %.1f, link sd %.1f | within 3 deg %.2f'%(*np.median(g[:,4:7],0),np.median(g[:,3]),np.median(g[:,7]),(x[:,3]<3).mean()))
