"""Generate multiresolution horizon hypotheses from the original NAC windows on Joshi, from dense/."""
import sys,hashlib
sys.path.insert(0,'.')
from pathlib import Path
from multiprocessing import Pool
import cv2,numpy as np,rasterio
from rasterio.windows import Window
from scipy.ndimage import map_coordinates
import terrain as tr
out=Path('../observability')
off=np.array([[0,0],[15,0],[-15,0],[0,15],[0,-15],[60,0],[-60,0],[0,60],[0,-60]])
def sample(z,s,x,y):
    c=len(z)//2
    return map_coordinates(z,np.broadcast_arrays(c-y/s,c+x/s),order=1,mode='nearest')
def noise(z,s,rng):
    a=z.copy()
    for length,sd in [(12,.18),(60,.55),(180,1.)]:
        g=cv2.GaussianBlur(rng.standard_normal(z.shape).astype('f'),(0,0),length/s)
        a+=g*sd/g.std()
    return a

def apollo(j):
    z,_,_=tr.grid(j)
    lat,lon=tr.positions[j][:2]
    with rasterio.open(Path.home()/f'apollo_bench/dtm/NAC_DTM_APOLLO{m}.TIF') as src:
        c=src.crs.to_dict()
        X=tr.R*np.deg2rad(lon-c['lon_0'])*np.cos(np.deg2rad(c['lat_ts']))
        Z=tr.R*np.deg2rad(lat)
        x,y=(~src.transform)*(X,Z)
        s=round(src.res[0])
        v=round(1100/s)
        l,t=int(x)-v,int(y)-v
        h=src.read(1,window=Window(l,t,v*2+1,v*2+1),masked=True,boundless=True).filled(np.nan)
        u=np.arange(-1000//s,1000//s+1)
        ratio=np.cos(np.deg2rad(c['lat_ts']))/np.cos(np.deg2rad(lat))
        fine=map_coordinates(h,np.broadcast_arrays(y-.5-t+u[:,None],x-.5-l+u*ratio),order=1,cval=np.nan)
        near=sample(z,50,u[None]*s,-u[:,None]*s)
        i=len(u)//2
        z=z+(fine[i,i]-near[i,i])
        mask=np.isfinite(fine)
        a=np.where(mask,fine,near+(fine[i,i]-near[i,i]))
        return a,s,z,mask.mean()

az=np.arange(720)[:,None]*np.pi/360
dx=np.sin(az);dy=np.cos(az)
def trace(z,s,x,y,r,eye):
    h=sample(z,s,x+dx*r,y+dy*r).astype(float)
    return np.rad2deg(np.arctan2(h-eye-2*(tr.R+h)*np.sin(r/(2*tr.R))**2,(tr.R+h)*np.sin(r/tr.R))).max(1)

def station(j):
    if m<12:
        z,s,far,frac=grid,step,None,1.
        origin=xy[j]
    else:
        z,s,far,frac=apollo(j)
        origin=np.zeros(2)
    # Preserve regional terrain beyond 800 m. All models use the same bearings.
    result=[]
    r=np.geomspace(.9,800,240)
    for res in [s,10,20,40,80]:
        if res==s:
            a=z;u=origin
        else:
            g=cv2.GaussianBlur(z,(0,0),.5*res/s)
            axis=np.arange(-12*80,961,res)
            a=sample(g,s,origin[0]+axis[None],origin[1]-axis[:,None])
            u=np.zeros(2)
        shapes=[]
        for x,y in off+u:
            eye=float(sample(a,res,np.array([x]),np.array([y]))[0])+1.6
            line=trace(a,res,x,y,r,eye)
            if far is not None:
                line=np.maximum(line,trace(far,50,x,y,np.arange(800,45001,50),eye))
            shapes.append(line)
        result.append(shapes)
    return np.array(result,dtype='f'),s,frac

if __name__=='__main__':
    for m in map(int,sys.argv[1:]):
        if m<12:
            d=np.load(f'../neighborhoods/block{m}.npz')
            xy=d['xy'];step=int(d['step'])
            src=np.load('../neighborhoods/'+str(d['site'])+'.npz')['z']
            assert hashlib.sha256(src.tobytes()).hexdigest()==str(d['digest'])
            rng=np.random.default_rng(56294+m)
            rng.uniform(0,2*np.pi);rng.uniform(-15,15,(24,2))
            grid=noise(src,step,rng)
            n=12
        else:
            tr.setup(m)
            n=len(tr.positions)
        with Pool(4) as pool:b,s,frac=zip(*pool.map(station,range(n)))
        H=np.stack(b)
        assert np.isfinite(H).all()
        if m<12:print('median/max discrepancy',np.percentile(abs(H[:,0,0]-d['map_sky']),[50,100]))
        print(m,H.shape,min(frac),flush=True)
        np.savez_compressed(out/f'bank{m}.npz',H=H,res=[s[0],10,20,40,80],offsets=off,valid=frac)
