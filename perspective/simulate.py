"""Spherical LOLA ray profiles and pinhole sky masks. No map labels enter extraction."""
import numpy as np,sys
from scipy.ndimage import map_coordinates
sys.path.insert(0,'../apollo16')
from calibrate import extract
from multiprocessing import Pool
R=1737400.
F=256/np.tan(np.deg2rad(24.5))
blocks=[('Imbrium',32,343),('Tranquillitatis',8,31),('far_n',8,165),('far_s',-35,150),('north',86,55),('south',-86,230)]

def shift(lat,lon,az,d):
    a,b=np.deg2rad([lat,lon])
    t=d/R
    p=np.arcsin(np.sin(a)*np.cos(t)+np.cos(a)*np.sin(t)*np.cos(az))
    q=b+np.arctan2(np.sin(az)*np.sin(t)*np.cos(a),np.cos(t)-np.sin(a)*np.sin(p))
    return np.rad2deg(p),np.rad2deg(q)%360

def profile(z,mid,lat,lon,n,step):
    def height(a,b):
        return .5*map_coordinates(z,[159.5+(mid-a)*128,b*128-.5],order=1,output=np.float64,cval=np.nan)
    eye=R+height(np.array([lat]),np.array([lon]))[0]+1.6
    d=np.arange(step,18001,step)[None,:]
    t=d/R
    out=[]
    for az in np.split(np.arange(n)*2*np.pi/n,n//360):
        r=R+height(*shift(lat,lon,az[:,None],d))
        out.append(np.arctan2(r*np.cos(t)-eye,r*np.sin(t)).max(1))
    h=np.rad2deg(np.concatenate(out))
    assert np.isfinite(h).all()
    return h

def rotation(yaw,pitch,roll):
    y,p,r=np.deg2rad([yaw,pitch,roll])
    c,s=np.cos,np.sin
    return np.array([[c(y),0,s(y)],[0,1,0],[-s(y),0,c(y)]])@np.array([[1,0,0],[0,c(p),s(p)],[0,-s(p),c(p)]])@np.array([[c(r),-s(r),0],[s(r),c(r),0],[0,0,1]])

v,u=np.mgrid[:512,:512]-255.5
rays=np.stack([u/F,-v/F,np.ones_like(u)],-1)
def render(h,pose):
    x,y,z=np.moveaxis(rays@rotation(*pose).T,-1,0)
    az=np.arctan2(x,z)*len(h)/(2*np.pi)
    sky=np.rad2deg(np.arctan2(y,np.hypot(x,z)))>map_coordinates(h,[az],order=1,mode='grid-wrap')
    image=np.where(sky,0,160).astype('uint8')
    # Pick a quarter turn from the image, with darker sky above.
    k=np.argmax([(np.rot90(image,i)*v).sum() for i in range(4)])
    return extract(np.rot90(image,k)),k

def make(args):
    mid,lat,lon,poses=args
    z=np.memmap(f'band{mid}.img',mode='r',dtype='<i2',shape=(320,46080))
    h=profile(z,mid,lat,lon,7200,40)
    terrain=profile(z,mid,lat,lon,3600,75)
    edge,k=zip(*(render(h,p) for p in poses))
    return terrain,edge,k

if __name__=='__main__':
    rng=np.random.default_rng(17122028)
    with Pool(4) as pool:
        for name,mid,lon in blocks:
            xy=[]
            while len(xy)<12:
                x,y=rng.uniform(-10000,10000,2)
                if all(np.hypot(x-a,y-b)>2500 for a,b in xy):xy.append((x,y))
            positions=[shift(mid,lon,np.arctan2(x,y),np.hypot(x,y)) for x,y in xy]
            poses=np.stack([rng.uniform(0,360,(12,3)),rng.uniform([-16,-20,-35],[10,20,35],(12,3)),rng.uniform([-15,-180,-180],[15,180,180],(12,3))],-1)
            result=pool.map(make,[(mid,a,b,p) for (a,b),p in zip(positions,poses)])
            T,E,K=map(np.array,zip(*result))
            np.savez_compressed(name+'.npz',terrain=T,edge=E.reshape(-1,96,2),turn=K.ravel(),pose=poses.reshape(-1,3),position=positions)
            print(name,np.median(T.std(1)),(E[...,1].mean(-1)<.1).sum(),flush=True)
