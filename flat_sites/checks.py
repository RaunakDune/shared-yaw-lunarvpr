"""Numerical checks against separate code.  python checks.py REGION     needs data/region{REGION}.npz"""
from run import *
from scipy.ndimage import map_coordinates
rng=np.random.default_rng(7);reg=sys.argv[1];D,S,U=load(reg);Z=D['map'].astype('d')/50;F=D['far'].astype('d');c=(len(Z)-1)/2;half=c*2
def ground(x,y):
    a=map_coordinates(Z,[c-y/2,c+x/2],order=1,mode='nearest');b=map_coordinates(F,[300-y/120,300+x/120],order=1,mode='nearest');return np.where(np.maximum(abs(x),abs(y))>half,b,a)
# 1 skylines by plain interpolation in double precision
G=(S[:,None]+P[None]).reshape(-1,2);k=rng.integers(len(G),size=6);h,d=U.skyline(G[k],eye=1.55);e=[]
for i,p in enumerate(G[k]):
    for a in rng.integers(A,size=60):
        t=a*np.pi/360;x,y=p[0]+RAD*np.sin(t),p[1]+RAD*np.cos(t);s=(ground(x,y)-ground(p[:1],p[1:])[0]-1.55-RAD**2/2/R)/RAD;e.append((abs(np.rad2deg(np.arctan(s.max()))-float(h[i,a])),abs(RAD[s.argmax()]-float(d[i,a]))))
e=np.array(e);print('skyline against double precision, 360 bearings: largest difference %.4f deg, same range at %.3f'%(e[:,0].max(),(e[:,1]<1).mean()))
# 2 first pass terms against a direct least squares fit
o=np.load(HERE/f'data/gear{reg}_0.npz');y,m,g=stitch(o['edge'],600.,o['R_clean'],o['group_clean']);v=int(m.sum(1).argmax());hh,dd=U.skyline(S,eye=1.55);w=1/(.05**2+torch.rad2deg(.4/dd)**2);T=terms(hh,w,torch.as_tensor(y[v:v+1],dtype=torch.float32,device=dev),torch.as_tensor(m[v:v+1],dtype=torch.float32,device=dev),.4);z=[];low=np.stack(np.unravel_index(np.argsort(T[0][0].cpu().numpy(),axis=None)[:200],T[0][0].shape),1)
for q in range(400):
    i,s=(rng.integers(len(S)),rng.integers(A)) if q<200 else low[q-200];a=np.flatnonzero(m[v]);j=(a+s)%A;B=np.c_[np.cos(np.deg2rad(j/2)),np.sin(np.deg2rad(j/2))];W=w[i].cpu().numpy().astype('d')[j];r=y[v,a]-hh[i].cpu().numpy()[j];th=rng.normal(0,2,2);H=np.vstack([B*np.sqrt(W)[:,None],np.eye(2)/.4]);b=np.r_[(r-B@th)*np.sqrt(W),0,0];t=np.linalg.lstsq(H,b,rcond=None)[0];full=((H@t-b)**2).sum()-np.log(W).sum()
    x,k_,K=(u[0,i,s].cpu().numpy() for u in T);z.append((full,float(x-2*th@k_+K[0]*th[0]**2+2*K[1]*th[0]*th[1]+K[2]*th[1]**2)))
z=np.array(z)
for k,u in (('random',z[:200]),('the best 200',z[200:])):print('view terms against direct least squares, %s: largest difference %.3f, terms from %.0f to %.0f'%(k,abs(u[:,0]-u[:,1]).max(),u[:,0].min(),u[:,0].max()))
# 3 a perfect skyline is found where it was made
hit=[];err=[]
for t in range(11):
    p=S[t]+P[rng.integers(len(P))];h1,_=U.skyline(p[None],eye=1.55);s=int(rng.integers(A));y1=torch.roll(h1[0],-s).cpu().numpy();V=12;yy=np.zeros((V,A));mm=np.zeros((V,A))
    for i in range(V):a=(np.arange(94)+i*60)%A;mm[i,a]=1;yy[i,a]=y1[a]
    B=banks(U,S,['search'])['search'] if t==0 else B;L,info=locate(*B,yy,mm,np.zeros(V,int),Q0,11);hit.append(int(L.argmax())==t);err.append((np.hypot(*(S[t]+P[info['position'][t]]-p)),abs((info['heading'][t]-s/2+180)%360-180)))
err=np.array(err);print('perfect skylines: %d of 11 sites, largest position error %.0f m, largest heading error %.1f deg'%(sum(hit),err[:,0].max(),err[:,1].max()))
s=D['sites'];q=np.hypot(*(s[:,None]-s[None]).transpose(2,0,1))+np.eye(11)*1e9;print('nearest pair of sites %.0f m, listed coordinates off by %.0f to %.0f m'%(q.min(),np.hypot(*(S-s).T).min(),np.hypot(*(S-s).T).max()))
