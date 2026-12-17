"""Make the simulated images separately from candidate scoring."""
import numpy as np,cv2,sys
import terrain as tr
from multiprocessing import Pool

def query(j,factor):
    z,step,_=tr.grid(j)
    rng=np.random.default_rng(24122026+100*tr.mission+j)
    dx,dy=factor*rng.normal(0,30,2)
    sd=np.exp(rng.uniform(np.log(.5),np.log(5)))
    length=rng.uniform(120,550)
    noise=cv2.GaussianBlur(rng.normal(size=z.shape).astype('f'),(0,0),length/(step*np.sqrt(2)))
    z=z+noise*sd/noise.std()
    s=tr.Surface(z,step,x=dx,y=dy,query=True)
    a,b=np.linspace(-1,1,512),np.arange(512)[:,None]
    Y,X=np.indices(z.shape,dtype='f')
    frames=[]; settings=[]
    for _ in range(3):
        pose=[rng.uniform(0,360),rng.uniform(-22,6),rng.uniform(-18,18)]
        az,el=rng.uniform(0,360),rng.uniform(6,30)
        d,_,norm=s.view(pose,tr.F,512)
        light=tr.sun(az,el)
        # Cast shadows on the perturbed query DEM, then sample at visible hits.
        cosel=np.cos(np.deg2rad(el))
        shadow=np.zeros_like(z)
        for r in np.geomspace(step,6000,24):
            test=tr.remap(z,X+light[0]*r/(step*cosel),Y-light[1]*r/(step*cosel))
            shadow=np.maximum(shadow,(test-z>r*light[2]/cosel).astype('f'))
        x,y=np.meshgrid((np.arange(512)-255.5)/tr.F,(255.5-np.arange(512))/tr.F)
        q=np.stack([x,y,np.ones_like(x)],-1)@tr.rotation(*pose).T
        azimuth=np.arctan2(q[:,:,0],q[:,:,2])
        mid=len(z)//2
        dark=tr.remap(shadow,mid+(dx+d*np.sin(azimuth))/step,mid-(dy+d*np.cos(azimuth))/step)
        incidence=np.maximum(0,norm@light)
        albedo=np.ones_like(d)
        for n,amp in [(12,.06),(55,.08),(260,.09)]:
            albedo+=cv2.resize(rng.normal(size=(n,n)).astype('f'),(512,512))*amp
        image=np.where(d>0,(19+215*incidence**.61*(1-.86*dark))*albedo,0)
        image=255*(image.clip(0,255)/255)**rng.uniform(.8,1.2)
        image=cv2.GaussianBlur(image,(5,5),1.)+rng.normal(0,3,image.shape)
        I=image.clip(0,255).astype('uint8')
        frames.append(I)
        oc=I.copy()
        first=np.argmax(d>0,axis=0)
        u=(np.arange(512)-rng.uniform(25,487))/rng.uniform(20,100)
        bump=rng.uniform(20,110)*np.sqrt(np.maximum(0,1-u**4))
        oc[(abs(u)<1)&(b>=first-bump)&(b<first+90)]=rng.integers(40,205)
        frames.append(oc)
        settings.append([*pose,az,el,dx,dy,sd,length])
    return np.stack(frames),np.array(settings)

import ms_collect as c
from hashlib import sha256

def pair(j):
    return np.stack([query(j,f)[0][::2] for f in (0,2)])

def test(m):
    tr.setup(m)
    with Pool(8) as pool:images=np.stack(pool.map(pair,range(12)),1).reshape(72,512,512)
    c.focals=np.full(len(images),tr.F)
    c.E=np.stack([tr.extract(x) for x in images])
    c.vis=c.E[:,:,1].mean(1)
    c.feats=[c.d.features(x,e) for x,e in zip(images,c.E)]
    bank=np.load(f'../probabilistic_dem/block{m}.npz')['bank'][:,:,0]
    c.P=np.empty((len(images),12,5,4))
    for k in range(5):
        a=c.d.run(bank[:,k,:,None],c.E,tr.F)
        b=a[...,0].argmax(2)
        i,j=np.indices(b.shape)
        c.P[:,:,k]=np.concatenate([a[i,j,b,:1],b[...,None]*.5,a[i,j,b,1:3]],2)
    with Pool(12) as pool:
        A=np.stack(pool.map(c.worker,[(j,k) for j in range(12) for k in range(5)],chunksize=1),1)
    assert np.isfinite(A).all()
    np.savez_compressed(f'msp{m}.npz',pose=c.P,ground=A.reshape(72,12,5,2,2,18),
                        vis=c.vis,pixels=sha256(images.tobytes()).hexdigest())
    print('paired',m,flush=True)

if __name__=='__main__':
    for m in (1,3,5,7):test(m)
