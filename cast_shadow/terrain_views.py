"""Prepare first-hit coordinates on Joshi. Run from dense/."""
import sys
sys.path[:0]=['../observability','.']
from pathlib import Path
from multiprocessing import Pool
import terrain_bank as tb
from terrain_bank import tr,sample,cv2,np
cv2.setNumThreads(1)
out=Path('../cast_shadow')
def station(j):
    if m<8:
        Z,s,_=tr.grid(j);far=None;frac=1.
        r=np.unique(np.r_[np.geomspace(.4,2000,240),np.arange(2000,32001,70)])
    else:
        Z,s,far,frac=tb.apollo(j)
        r=np.r_[np.geomspace(.4,800,300),np.arange(850,45001,50)]
    eye=Z[len(Z)//2,len(Z)//2]+1.6
    levels=np.deg2rad(np.arange(-670,421)*.1)
    blocks=[]
    for a in np.array_split(np.arange(1440)*np.pi/720,8):
        x=np.sin(a[:,None])*r
        y=np.cos(a[:,None])*r
        if far is None:h=sample(Z,s,x,y)
        else:h=np.c_[sample(Z,s,x[:,:300],y[:,:300]),sample(far,50,x[:,300:],y[:,300:])]
        slope=np.arctan2((tr.R+h)*np.cos(r/tr.R)-tr.R-eye,(tr.R+h)*np.sin(r/tr.R))
        idx=np.stack([np.searchsorted(v,levels) for v in np.maximum.accumulate(slope,axis=1)])
        k=idx.clip(1,len(r)-1);row=np.arange(len(a))[:,None]
        lo=slope[row,k-1];hi=slope[row,k]
        f=((levels-lo)/np.maximum(hi-lo,1e-10)).clip(0,1)
        blocks.append(np.where(idx<len(r),r[k-1]+f*(r[k]-r[k-1]),0))
    atlas=np.concatenate(blocks).T.astype('f')
    xy=np.zeros((len(P),80,80,2),'f')
    u=(np.arange(80)+.5)*512/80-256
    x,y=np.meshgrid(u,-u)
    for i in np.where(valid)[0]:
        rays=np.stack([x/focals[i],y/focals[i],np.ones_like(x)],2)
        east,up,north=np.moveaxis(rays@tr.rotation(*P[i,j,1:]).T,2,0)
        a=np.arctan2(east,north)
        e=np.rad2deg(np.arctan2(up,np.hypot(east,north)))
        d=atlas[np.rint(e*10+670).astype(int).clip(0,1090),np.rint(a*720/np.pi).astype(int)%1440]
        xy[i]=np.stack([d*np.sin(a),d*np.cos(a)],2)
    np.savez(out/f'grid{m}_{j}.npz',z=Z.astype('f'),s=s,far=far.astype('f') if far is not None else np.zeros((1,1),'f'),xy=xy,frac=frac,R=tr.R)
    return frac
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):
        tr.setup(m);tb.m=m
        q=np.load(f'../morph_ot/query{m}.npz')
        P=q['P'];valid=q['valid']
        focals=np.full(len(P),tr.F) if m<8 else np.load(f'../marginal/input{m}.npz')['f']
        with Pool(5) as p:result=p.map(station,range(P.shape[1]))
        print(m,len(P),min(result),flush=True)
