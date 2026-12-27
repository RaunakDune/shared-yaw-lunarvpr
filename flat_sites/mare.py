"""Procedural mare terrain. A region is a 2 m height field 16.4 km wide on top of LDEM 128 relief of a real mare.
Craters follow the equilibrium and production distributions of small lunar craters. The map is a blurred and noisy copy of the same surface."""
import ctypes,json,os
import numpy as np
from pathlib import Path
from scipy.ndimage import gaussian_filter,map_coordinates
HERE=Path(__file__).resolve().parent;R=1737400.;N=8192;ST=2.;LIB=ctypes.CDLL(str(HERE/'stamp.so'));SRC=Path(os.environ.get('SRC',HERE/'src'))
def craters(z,st,rng,k,lo,hi,deq,clear=None):
    """Cumulative density k D^-2 per square meter below the equilibrium diameter deq and k deq D^-3 above it. clear=(x,y,r) keeps craters off a spot."""
    n=len(z);A=(n*st)**2;D=[]
    if lo<deq:h=min(hi,deq);m=rng.poisson(k*(lo**-2-h**-2)*A);D.append((lo**-2-rng.random(m)*(lo**-2-h**-2))**-.5)
    if hi>deq:l=max(lo,deq);m=rng.poisson(k*deq*(l**-3-hi**-3)*A);D.append((l**-3-rng.random(m)*(l**-3-hi**-3))**(-1/3))
    D=np.concatenate(D);m=len(D);I,J=rng.uniform(0,n,(2,m));f=.01+.13*rng.random(m)**2;e=rng.uniform(.88,1.14,m)
    if clear is not None:ok=np.hypot((J-n/2)*st-clear[0],-(I-n/2)*st-clear[1])>clear[2]+D/2;I,J,D,f,e=(v[ok] for v in (I,J,D,f,e))
    p=lambda v:np.ascontiguousarray(v,'d').ctypes.data_as(ctypes.c_void_p);K=[np.ascontiguousarray(v,'d') for v in (I,J,D,f,e)]
    LIB.stamp(z.ctypes.data_as(ctypes.c_void_p),n,ctypes.c_double(st),len(D),*[v.ctypes.data_as(ctypes.c_void_p) for v in K]);return len(D)
def fbm(rng,n,st,H,slope,cut=1500.):
    """Gaussian relief with Hurst exponent H below wavelength cut and an RMS slope given in degrees over 100 m."""
    fx=np.fft.rfftfreq(n,st);fy=np.fft.fftfreq(n,st)[:,None];f=np.hypot(fx,fy);f[0,0]=1;a=f**-(H+1)*(1-np.exp(-(f*cut)**4));a[0,0]=0
    z=np.fft.irfft2(np.fft.rfft2(rng.normal(size=(n,n)).astype('f'))*a,(n,n)).astype('f');s=int(100/st);return z*np.float32(100*np.tan(np.deg2rad(slope))/np.std(z[s:]-z[:-s]))
class Far:
    """LDEM 128 in local east and north meters around a point."""
    def __init__(s,band,lat,lon):s.a=np.memmap(SRC/f'band{band}.img',mode='r',dtype='<i2',shape=(320,46080));s.band,s.lat,s.lon=band,np.deg2rad(lat),np.deg2rad(lon)
    def __call__(s,x,y,order=1):
        g=np.hypot(x,y)/R;t=np.arctan2(x,y);la=np.arcsin(np.sin(s.lat)*np.cos(g)+np.cos(s.lat)*np.sin(g)*np.cos(t));lo=s.lon+np.arctan2(np.sin(t)*np.sin(g)*np.cos(s.lat),np.cos(g)-np.sin(s.lat)*np.sin(la))
        row=(s.band+1.25-np.rad2deg(la))*128-.5;col=(np.rad2deg(lo)%360)*128-.5;i0,j0=int(row.min())-3,int(col.min())-3;i1,j1=int(row.max())+4,int(col.max())+4;assert i0>=0 and i1<320,'point leaves the strip'
        return map_coordinates(s.a[i0:i1,j0:j1].astype('d')*.5,[row-i0,col-j0],order=order)
def region(seed,band,lat,lon):
    """Truth and map on the 2 m grid, north up, with the drawn terrain parameters."""
    rng=np.random.default_rng(550000+seed);far=Far(band,lat,lon);c=np.linspace(-1,1,257)*(N/2-.5)*ST;X,Y=np.meshgrid(c,-c);b=far(X,Y,3).astype('f');v=np.arange(N,dtype='f')*256/(N-1)
    import cv2;base=cv2.remap(b,*np.meshgrid(v,v),cv2.INTER_CUBIC)
    p=dict(k=float(.02*3**rng.random()),deq=float(60*4**rng.random()),H=float(rng.uniform(.7,.9)),slope=float(rng.uniform(.3,.9)),noise=float(.08*4**rng.random()),corr=float(rng.uniform(3,8)),blur=float(rng.uniform(3,6)))
    z=base+fbm(rng,N,ST,p['H'],p['slope']);p['craters']=craters(z,ST,rng,p['k'],6.,500.,p['deq'])
    e=gaussian_filter(rng.normal(size=(N,N)).astype('f'),p['corr']/ST);e*=np.float32(p['noise']/e.std());w=fbm(rng,N,ST,.5,.05,3000.)
    m=gaussian_filter(z,p['blur']/ST)+e+w;return z,m,far,p
def slopes(z,st,L=(4,10,16,30,60,120,240)):
    """Median and mean two-point slope in degrees at several baselines."""
    o=[]
    for l in L:
        s=max(1,int(round(l/st)));a=np.concatenate([np.abs(z[s:]-z[:-s])[::7,::7].ravel(),np.abs(z[:,s:]-z[:,:-s])[::7,::7].ravel()]);a=np.rad2deg(np.arctan(a[np.isfinite(a)]/(s*st)));o.append((np.median(a),a.mean()))
    return np.round(np.array(o).T,2)
if __name__=='__main__':
    import sys,time
    for q in range(4):
        t=time.time();z,m,far,p=region(90+q,32,32.,[-18.,-22.,17.,19.][q]);print({k:round(v,3) for k,v in p.items()},round(time.time()-t,1),'s');print(' truth',slopes(z,ST).tolist());print(' map  ',slopes(m,ST).tolist(),'height SD',round(float(z.std()),1),flush=True)
    import rasterio
    for s in ('MRECRISIUM1','OCNSPRCLRM1','IMBRIUM1','FECNDITATS2','GRUITHMARE1','CHANGE3','BERESHEET1','CHANGE501'):
        try:d=rasterio.open(SRC/f'NAC_DTM_{s}.TIF');a=d.read(1,masked=True).filled(np.nan);print(s,d.res[0],a.shape,slopes(a,d.res[0]).tolist(),flush=True)
        except Exception as e:print(s,str(e)[:100])
