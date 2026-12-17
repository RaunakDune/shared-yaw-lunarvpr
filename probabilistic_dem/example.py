"""Cross-check C++ horizon winners and save an illustrative simulated line of sight."""
import numpy as np
from render import field,cast,height,raster,shift,az

def raycheck():
    # A designed crossing and its antithetic twin.
    grid=np.zeros((27,27,8),'f')
    grid[18,13,:]=2
    d=np.array([500.,1000.])
    v=cast(grid,100,0,0,np.array([0.]),d,np.array([[0.,1.5]]),0.)[0]
    assert v[1]==1000 and (v[34:42]==500).all() and (v[42:]==1000).all()
    assert (v[2:10]>v[18:26]).all() and np.allclose(v[10:18],v[26:34])
    print('two-ridge crossing passed')
from sites import R as radius
if __name__=='__main__':
    raycheck()
    mid,_,a,b=np.load('sites.npz')['blocks'][0,0]
    raw=raster(int(mid))
    g=height(raw,mid,np.array([a]),np.array([b]))[0]
    f=field(22122000,665)
    d=np.arange(80,32001,80,dtype=float)
    t=az
    h=height(raw,mid,*shift(a,b,t[:,None],d))
    result=cast(f,100,0,0,t,d,h,g)
    from scipy.ndimage import map_coordinates
    nominal=np.rad2deg(np.arctan(result[:,0]))
    fixed=np.rad2deg(np.arctan(result[:,18]))
    recast=np.rad2deg(np.arctan(result[:,2]))
    i=np.flatnonzero((abs(result[:,1]-result[:,34])>=1000)&(recast-fixed>.05))[0]
    # Independent spherical calculation on this bearing.
    n=map_coordinates(f[:,:,0],[332+np.cos(t[i])*d/100,332+np.sin(t[i])*d/100],order=1)
    def angles(z,ground):
        r=radius+z
        return np.rad2deg(np.arctan2(r*np.cos(d/radius)-radius-ground-1.6,r*np.sin(d/radius)))
    orig=angles(h[i],g)
    pert=angles(h[i]+n,g+float(f[332,332,0]))
    assert np.allclose([orig.max(),pert.max(),pert[orig.argmax()]],[nominal[i],recast[i],fixed[i]],atol=1e-5)
    assert d[orig.argmax()]==result[i,1] and d[pert.argmax()]==result[i,34]
    print('camera',a,b,i/10,'distances',d[orig.argmax()],d[pert.argmax()],'angles',orig.max(),pert.max(),pert[orig.argmax()])
    np.savez_compressed('example.npz',d=d,before=orig,after=pert,bearing=i/10,lat=a,lon=b)
