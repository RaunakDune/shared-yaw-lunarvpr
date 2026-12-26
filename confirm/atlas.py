"""DEM-only viewshed atlas. No photograph, label, fitted pose or query ray access."""
import numpy as np,sys,hashlib
from scipy.ndimage import map_coordinates
from multiprocessing import Pool
from pathlib import Path
def station(path):
    d=np.load(path)
    s=int(d['s']);R=float(d['R']);z=d['z'];far=d['far']
    dual=far.size>1
    edge=len(far)//2*50 if dual else len(z)//2*s
    def height(x,y):
        def at(g,h):
            c=len(g)//2
            return map_coordinates(g,[c-y/h,c+x/h],order=1,mode='nearest')
        a=at(z,s)
        return np.where(x*x+y*y<=800**2,a,at(far,50)) if dual else a
    az=np.arange(360)[:,None]*np.pi/180
    r=np.unique(np.r_[np.geomspace(.5,1800,240),np.arange(1800,edge,60)])
    eye=z[len(z)//2,len(z)//2]+1.6
    h=height(r*np.sin(az),r*np.cos(az))
    a=np.arctan2((R+h)*np.cos(r/R)-R-eye,(R+h)*np.sin(r/R))
    top=a.max(1)
    ds=[r[a.argmax(1)]]
    for gap in [.3,1.5,6]:
        ds.append(r[(a>=top[:,None]-np.deg2rad(gap)).argmax(1)])
    dist=np.stack(ds,1)
    x=dist*np.sin(az);y=dist*np.cos(az)
    H=height(x,y)
    step=np.where(dist>800,50,s) if dual else np.full_like(x,s)
    dx=(height(x+step,y)-height(x-step,y))/(2*step)
    dy=(height(x,y+step)-height(x,y-step))/(2*step)
    n=np.stack([x/R-dx,y/R-dy,np.ones_like(x)],2)
    n/=np.linalg.norm(n,axis=2,keepdims=True)
    # Max blocking angles for the Sun, including curvature.
    t=np.geomspace(s,28000,48)
    out=[]
    for theta in np.arange(0,360,5)*np.pi/180:
        u,v=np.sin(theta),np.cos(theta)
        X=x[...,None]+t*u;Y=y[...,None]+t*v
        slope=(height(X,Y)-H[...,None])/t-(t/2+(x*u+y*v)[...,None])/R
        slope[np.maximum(abs(X),abs(Y))>edge]=-np.inf
        out.append(np.rad2deg(np.arctan(slope.max(2))))
    return np.rad2deg(top),dist,n,np.stack(out,2)
if __name__=='__main__':
    with Pool(4) as pool:
        for name in sys.argv[1:]:
            m=int(name[1:])
            source=Path('.' if name[0]=='f' else '../visibility' if name[0]=='p' else '../orientation' if 8<=m<=11 else '../cast_shadow')
            paths=[source/f'grid{m}_{j}.npz' for j in range({15:9,16:11,17:11}.get(m,12))]
            fields=zip(*pool.map(station,paths))
            np.savez_compressed('map_'+name+'.npz',**{k:np.stack(v).astype('f2') for k,v in zip(['top','dist','n','limit'],fields)})
            print(name,flush=True)
