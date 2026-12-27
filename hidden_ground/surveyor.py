"""Surveyor 3 and Surveyor 7: one panorama each against the LROC terrain model of the site, without a Sun heading.  python surveyor.py        DRY=1 mirrors the skylines, to test the code without seeing a result
The panoramas give directions within the picture but no level, so a constant from -4 to 9 degrees in steps of 0.5 is unknown like the place, and the score is averaged over both, for every method alike. Places are 20 m apart. The panorama is cut into eight views that share a heading, a tilt and a place. The camera stood about 1.6 m above the ground.
Candidates on the NAC model, at least 100 m from its edge and on slopes of at most 15 degrees: the site, ten random places at least 600 m apart within 5 km, and for a rank 200 places at least 300 m apart within 8 km (Surveyor 7) or 60 at least 200 m apart (Surveyor 3, whose model is small)."""
import sys,json
sys.argv=[sys.argv[0],'x','x'];from run import *
DRY=bool(os.environ.get('DRY'));D=HERE/'data';Y=np.load(D/'surveyor_sky.npz');rows={};C0=np.arange(-4.,9.1,.5);u={**W,**KZ}
for w in ('3','7'):
    G=np.load(D/f'surveyor_ground{w}.npz');M=Map([(G['z'],5.,0,0,7990.),(G['far'],120.,0,0,35900.)],dev);rng=np.random.default_rng(840000+int(w));import cv2;k=cv2.erode(np.unpackbits(G['nac'])[:3200*3200].reshape(3200,3200),np.ones((41,41),'u1'))
    def places(n,apart,reach,out):
        while len(out)<n:
            p=rng.uniform(-reach,reach,2)
            if np.hypot(*p)>reach or np.hypot(*p)<apart or not k[int(1599.5-p[1]/5),int(1599.5+p[0]/5)] or any(np.hypot(*(p-o))<apart for o in out):continue
            x=torch.tensor([[p[0]+30,p[0]-30,p[0],p[0]]],dtype=torch.float32,device=dev);y=torch.tensor([[p[1],p[1],p[1]+30,p[1]-30]],dtype=torch.float32,device=dev);h=M.height(x,y)[0]
            if torch.rad2deg(torch.atan(torch.hypot(h[0]-h[1],h[2]-h[3])/60))<=15:out.append(p)
        return out
    C=np.r_[[[0.,0.]],places(10,600,5000,[]),places(*((200,300) if w=='7' else (60,200)),7900,[])];sets=[np.arange(11)]+[np.r_[0,11+10*b+np.arange(10)] for b in range((len(C)-11)//10)];y0,m0=Y[f'y{w}'],Y[f'm{w}']
    if DRY:y0,m0=y0[::-1].copy(),m0[::-1].copy()
    y=np.zeros((8,720));m=np.zeros((8,720))
    for v in range(8):y[v,v*90:v*90+90]=y0[v*90:v*90+90];m[v,v*90:v*90+90]=m0[v*90:v*90+90]
    g=np.zeros(8,int);q0=dict(pol.Q0,lim=1.5,kd=0.,pd=.1);q={**q0,**QX,'own':u['own']};S={};t0=time.time()
    L16=base.lattice(60.,20.);nc=len(C0);cc=torch.as_tensor(C0,dtype=torch.float32,device=dev)[None,None,:,None]
    for si,ix in enumerate(sets):
        n=len(ix);K=Bank(M,(C[ix][:,None]+L16[None]).reshape(-1,2),1.6,q,u,rad=RAD[RAD<33000]);wide=lambda t,s=0.:(t.reshape(*t.shape[:-2],n*len(L16),1,720)-s*cc[0]).expand(*t.shape[:-2],n*len(L16),nc,720).reshape(*t.shape[:-2],-1,720)
        K.h,K.d,K.m,K.b=wide(K.h,1.),wide(K.d),wide(K.m,1.),wide(K.b);S['old',si]=frozen(K,None,None,np.arange(8),g,None,y,m,n,q0,None,0.,False).cpu().numpy();S['new',si]=score(table(K,y,m,g,n,q,{'none':None},np.arange(0,len(L16)*nc,2))['none'],np.ones(len(K.ks))/len(K.ks),K.zs,np.ones(1))[0].cpu().numpy()
        print(w,si,round(time.time()-t0),'s',flush=True)
    rows.update({f'{w}|{n}|{i}':v for (n,i),v in S.items()});rows[f'{w}|places']=C
np.savez(D/('surveyor_dry.npz' if DRY else 'surveyor_scores.npz'),**rows)
