"""Make the simulated images separately from candidate scoring."""
import numpy as np,cv2,sys
import terrain as tr
from multiprocessing import Pool

def query(j):
    z,step,_=tr.grid(j)
    rng=np.random.default_rng(24122026+100*tr.mission+j)
    dx,dy=rng.normal(0,30,2)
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
if __name__=='__main__':
    for m in range(8):
        tr.setup(m)
        with Pool(4) as pool:images,settings=map(np.stack,zip(*pool.map(query,range(12))))
        np.savez_compressed(f'sim{m}.npz',images=images.reshape(-1,512,512),settings=settings)
        print(m,images.mean(),flush=True)
