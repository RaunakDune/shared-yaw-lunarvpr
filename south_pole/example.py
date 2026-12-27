"""Pick simulated test views for the figure where the edge in the photograph is the lit edge and not the true skyline. python example.py OUT.jpg"""
import sys,glob,json,cv2,numpy as np
from pathlib import Path
B=[*range(601,607),*range(611,617)];R=[];U=18+5*np.arange(96);P=None
sys.path[:0]=['../flat_sites','.'];import locate;P=locate.lattice(60.,8.)
w=np.load('../south_pole/data/sites601.npz')
def shift(block,n,radius=50.):w=np.random.default_rng(590000+int(block));a=w.uniform(0,2*np.pi,n);r=radius*np.sqrt(w.random(n));return np.c_[r*np.cos(a),r*np.sin(a)]
for b in B:
    S=np.load(f'data/sites{b}.npz')['sites'];sh=shift(b,11)
    for j in range(11):
        o=np.load(f'data/obs{b}_{j}.npz');K=np.load(glob.glob(f'data/bank/{b}_{j}_s8_*')[0]);k=j*len(P)+int(np.argmin(np.hypot(*(P+sh[j]-o['eye'][:,:2].mean(0)).T)));hg,hl=K[0,k],K[2,k]
        for i in range(len(o['C'])):
            e=o['edge'][i];ok=e[:,1]>=.1
            if ok.mean()<.7:continue
            r=np.c_[(U-255.5)/600,-(e[:,0]-255.5)/600,np.ones(96)]@o['C'][i].T;az=(np.rad2deg(np.arctan2(r[:,0],r[:,2]))%360)*2;el=np.rad2deg(np.arcsin(r[:,1]/np.linalg.norm(r,axis=1)));a=np.interp(az,np.arange(721),np.r_[hg,hg[0]]);c=np.interp(az,np.arange(721),np.r_[hl,hl[0]]);R.append((np.sqrt(np.mean((el-a)[ok]**2)),np.sqrt(np.median((el-c)[ok]**2)),b,j,i,float(o['sun'][1]),float(o['seen']),float(np.mean(a-c))))
R=np.array(R);print(len(R),'views');print('median offset of the found edge from the true skyline %.2f deg, from the lit edge %.2f deg'%(np.median(R[:,0]),np.median(R[:,1])));print('share of views whose edge lies more than 1 degree off the true skyline %.2f'%(R[:,0]>1).mean())
q=R[(R[:,1]<.35)&(R[:,0]>2)];q=q[np.argsort(-q[:,0])][:12];print(np.round(q,2));T=[]
def curve(C,h):
    v=np.arange(0,512,.5);y=[]
    for u in range(0,512,4):
        r=np.c_[np.full_like(v,(u-255.5)/600),-(v-255.5)/600,np.ones_like(v)]@C.T;az=(np.rad2deg(np.arctan2(r[:,0],r[:,2]))%360)*2;el=np.rad2deg(np.arcsin(r[:,1]/np.linalg.norm(r,axis=1)));y.append(v[np.argmin(abs(el-np.interp(az,np.arange(721),np.r_[h,h[0]])))])
    return np.c_[np.arange(0,512,4),y]
out={}
for x in q:
    b,j,i=map(int,x[2:5]);o=np.load(f'data/obs{b}_{j}.npz');K=np.load(glob.glob(f'data/bank/{b}_{j}_s8_*')[0]);sh=shift(b,11);k=j*len(P)+int(np.argmin(np.hypot(*(P+sh[j]-o['eye'][:,:2].mean(0)).T)));im=cv2.imread(f'data/frames/{b}_{j}_{i}.jpg',0);c1=curve(o['C'][i],K[0,k]);c2=curve(o['C'][i],K[2,k]);out[f'{b}_{j}_{i}']=dict(im=im,true=c1,lit=c2,edge=o['edge'][i]);m=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR);cv2.polylines(m,[c1.astype(int)],False,(255,160,60),2);cv2.polylines(m,[c2.astype(int)],False,(0,140,255),2);[cv2.circle(m,(int(u),int(v)),2,(0,255,0),-1) for u,(v,w) in zip(U,o['edge'][i]) if w>=.1];cv2.putText(m,f'{b}_{j}_{i} sun {x[5]:.1f}',(8,22),0,.6,(255,255,255),1);T.append(m)
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(T[k:k+4]) for k in range(0,12,4)]));np.savez_compressed('data/example.npz',**{f'{k}|{n}':v for k,d in out.items() for n,v in d.items()})
