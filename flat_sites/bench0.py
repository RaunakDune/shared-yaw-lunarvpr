"""First question, with terrain alone: can a whole measured skyline tell flat sites apart, and what does the unknown position of the camera cost?"""
import sys,time,numpy as np,torch
from mare import *;from near import *
dev='cuda';torch.set_grad_enabled(False);G=np.arange(-60,61,6.);gx,gy=np.meshgrid(G,G);ok=np.hypot(gx,gy)<=60;GR=np.c_[gx[ok],gy[ok]];T={}
def sites(rng,n=11,apart=600,reach=5000):
    p=[]
    while len(p)<n:
        q=rng.uniform(-reach,reach,2)
        if np.hypot(*q)<reach and all(np.hypot(*(q-o))>apart for o in p):p.append(q)
    return np.array(p)
for q,(band,lat,lon) in enumerate([(32,32.,-18.),(32,32.,17.),(8,8.0,30.),(8,8.0,-50.),(32,32.,-55.),(8,8.0,-48.)]):
    t=time.time();z,m,far,p=region(90+q,band,lat,lon);rng=np.random.default_rng(q);S=sites(rng);c=np.arange(-300,301)*120.;X,Y=np.meshgrid(c,-c);F=far(X,Y)
    U=Surface(z,ST,F,120.,dev);M=Surface(m,ST,F,120.,dev);res={}
    P=(S[:,None]+GR[None]).reshape(-1,2);h,d=M.skyline(P);h0,d0=M.skyline(S);hf,df=M.skyline(S,least=500.);hF,dF=M.skyline(P,least=500.);ht,dt=U.skyline(P);o=len(GR);one=lambda x:torch.ones_like(x)
    for rep in range(4):
        a=rng.uniform(0,2*np.pi,11);r=50*np.sqrt(rng.random(11));off=np.c_[r*np.cos(a),r*np.sin(a)];y,_=U.skyline(S+off,eye=1.55);w=np.random.default_rng(q*10+rep);y=y+torch.as_tensor(w.normal(0,.1,y.shape),dtype=torch.float32,device=dev)
        for name,H,W,n in (('center',h0,one(h0),1),('relief beyond 500 m',hf,one(hf),1),('relief beyond 500 m, position search',hF,one(hF),o),('position search',h,one(h),o),('position search, range weights',h,1/(.12**2+torch.rad2deg(.8/d)**2),o),('center, range weights',h0,1/(.12**2+torch.rad2deg(.8/d0)**2),1),('position search on the true surface',ht,one(ht),o)):
            m1=torch.ones_like(y);E,_=energies(H,W,y,m1,offset=True);
            if 'weights' in name:E=E+(-torch.log(W)).sum(-1)[None,:,None]
            e=E.min(-1).values.reshape(11,11,n).min(-1).values;k=e.argmin(1).cpu().numpy();T.setdefault(name,[]).extend((k==np.arange(11)).tolist())
    print(q,{k:round(v,2) for k,v in p.items()},'relief SD',h0.std(1).median().item(),'range quartiles',np.percentile(d0.cpu(),[25,50,75]),round(time.time()-t,1),'s',flush=True)
    print('   ',{k:f'{np.mean(v[-44:]):.2f}' for k,v in T.items()},flush=True)
for k,v in T.items():print('%-45s %3d of %d'%(k,sum(v),len(v)))
