"""Paired synthetic perturbations, before fixing any photo scores."""
import sys
import numpy as np
from multiprocessing import Pool
from scipy.ndimage import gaussian_filter1d,map_coordinates
sys.path.insert(0,'../perspective')
from simulate import blocks,profile,shift,rays,rotation,extract

def draw(arg):
    mid,lat,lon,seed=arg
    rng=np.random.default_rng(seed)
    dem=np.memmap(f'../perspective/band{mid}.img',mode='r',dtype='<i2',shape=(320,46080))
    # A random camera position per site, three orientations at that position.
    dx,dy=rng.normal(0,30,2)
    h=profile(dem,mid,*shift(lat,lon,np.arctan2(dx,dy),np.hypot(dx,dy)),7200,40)
    samples=[]
    settings=[]
    for j in range(3):
        pose=[rng.uniform(0,360),rng.uniform(-22,6),rng.uniform(-18,18)]
        x,y,z=np.moveaxis(rays@rotation(*pose).T,-1,0)
        az=np.arctan2(x,z)*len(h)/(2*np.pi)
        el=np.rad2deg(np.arctan2(y,np.hypot(x,z)))
        sigma=np.exp(rng.uniform(np.log(.04),np.log(.6)))
        width=rng.uniform(1,6)
        noise=gaussian_filter1d(rng.normal(size=len(h)),width*20,mode='wrap')
        noise*=sigma/noise.std()
        # Foreground: contiguous, rounded or boxy obstruction above the horizon.
        center=rng.integers(25,487)
        radius=rng.uniform(18,92)
        height=rng.uniform(12,100)
        u=abs((np.arange(512)-center)/radius)
        bump=height*np.maximum(0,1-u**rng.choice([2,8,32]))**.5
        edges=[]
        for terrain in (h,h+noise):
            delta=el-map_coordinates(terrain,[az],order=1,mode='grid-wrap')
            image=np.where(delta<=0,160,0).astype(np.uint8)
            edges.append(extract(image))
            # Preserve the sky in columns where the true ground is off screen.
            first=np.argmax(image>0,axis=0)
            mask=(np.arange(512)[:,None]>=first-bump)&(np.arange(512)[:,None]<first)
            image[mask]=205
            edges.append(extract(image))
        samples.append(edges)
        settings.append([*pose,dx,dy,sigma,width,center,radius,height])
    return samples,settings

if __name__=='__main__':
    out={}
    with Pool(4) as pool:
        for b,(name,mid,_) in enumerate(blocks):
            pos=np.load('../perspective/'+name+'.npz')['position']
            edges,settings=zip(*pool.map(draw,[(mid,a,c,18122026+b*100+i) for i,(a,c) in enumerate(pos)]))
            out[name]=np.array(edges).reshape(36,4,96,2)
            out[name+'_settings']=np.array(settings).reshape(36,-1)
            print(name,flush=True)
    np.savez_compressed('cases.npz',**out)
