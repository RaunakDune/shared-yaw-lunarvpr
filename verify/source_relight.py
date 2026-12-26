"""Paired changes in solar elevation and azimuth on the benchmark query surfaces."""
import sys,hashlib
sys.path.insert(0,'.')
import numpy as np,cv2
from multiprocessing import Pool
import terrain as tr
from pathlib import Path

out=Path('../semantic')
def query(j):
    z,step,_=tr.grid(j)
    rng=np.random.default_rng(812730+100*tr.mission+j)
    dx,dy=rng.normal(0,30,2)
    sd=np.exp(rng.uniform(np.log(.5),np.log(5)))
    length=rng.uniform(120,550)
    noise=cv2.GaussianBlur(rng.normal(size=z.shape).astype('f'),(0,0),length/(step*np.sqrt(2)))
    z=z+noise*sd/noise.std()
    s=tr.Surface(z,step,x=dx,y=dy,query=True)
    Y,X=np.indices(z.shape,dtype='f')
    az,el=rng.uniform(0,360),rng.uniform(6,30)
    solar=[(az,el)]+[((az+a)%360,h) for h in (8,28) for a in (0,180)]
    lights=[]
    for angle,height in solar:
        light=tr.sun(angle,height)
        cosel=np.cos(np.deg2rad(height))
        shadow=np.zeros_like(z)
        for r in np.geomspace(step,6000,24):
            test=tr.remap(z,X+light[0]*r/(step*cosel),Y-light[1]*r/(step*cosel))
            shadow=np.maximum(shadow,(test-z>r*light[2]/cosel).astype('f'))
        lights.append((light,shadow))
    yaw=rng.uniform(0,360)
    advance=rng.choice([-1,1])*rng.uniform(17,30)
    x,y=np.meshgrid((np.arange(512)-255.5)/tr.F,(255.5-np.arange(512))/tr.F)
    frames=[]
    for i in range(12):
        pose=[(yaw+i*advance+rng.normal(0,2))%360,rng.uniform(-22,6),rng.uniform(-18,18)]
        d,_,norm=s.view(pose,tr.F,512)
        q=np.stack([x,y,np.ones_like(x)],-1)@tr.rotation(*pose).T
        phi=np.arctan2(q[:,:,0],q[:,:,2])
        mid=len(z)//2
        albedo=np.ones_like(d)
        for n,amp in [(12,.06),(55,.08),(260,.09)]:
            albedo+=cv2.resize(rng.normal(size=(n,n)).astype('f'),(512,512))*amp
        gamma=rng.uniform(.8,1.2)
        random_noise=rng.normal(0,3,d.shape)
        first=np.argmax(d>0,axis=0)
        u=(np.arange(512)-rng.uniform(25,487))/rng.uniform(20,100)
        bump=rng.uniform(20,110)*np.sqrt(np.maximum(0,1-u**4))
        b=np.arange(512)[:,None]
        mask=(abs(u)<1)&(b>=first-bump)&(b<first+90)
        level=rng.integers(40,205)
        occlude=rng.random()<.35
        views=[]
        for light,shadow in lights:
            dark=tr.remap(shadow,mid+(dx+d*np.sin(phi))/step,mid-(dy+d*np.cos(phi))/step)
            incidence=np.maximum(0,norm@light)
            im=np.where(d>0,(19+215*incidence**.61*(1-.86*dark))*albedo,0)
            im=255*(im.clip(0,255)/255)**gamma
            im=(cv2.GaussianBlur(im,(5,5),1.)+random_noise).clip(0,255).astype('uint8')
            if occlude:im[mask]=level
            views.append(im)
        frames.append(views)
    return np.stack(frames),solar

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):
        assert 0<=m<8
        tr.setup(m)
        with Pool(6) as pool:frames,solar=zip(*pool.map(query,range(12)))
        frames=np.concatenate(frames)
        digest=hashlib.sha256(frames[:,0].tobytes()).hexdigest()
        assert digest==str(np.load(f'pset{m}.npz')['pixels'])
        np.save(out/f'light{m}.npy',frames[:,1:].transpose(1,0,2,3))
        np.save(out/f'sun{m}.npy',np.array(solar)[:,1:])
        print('native hash verified',m,digest,flush=True)
