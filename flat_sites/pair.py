"""Differences between two NAC terrain models of the same ground: APOLLO15 and APOLLO15_2. Terrain only."""
import numpy as np,rasterio
from pathlib import Path
from mare import SRC
from scipy.ndimage import map_coordinates,gaussian_filter
A=rasterio.open(Path.home()/'apollo_bench/dtm/NAC_DTM_APOLLO15.TIF');B=rasterio.open(SRC/'NAC_DTM_APOLLO15_2.TIF');print(A.bounds,A.res,A.crs.to_dict());print(B.bounds,B.res,B.crs.to_dict())
from pyproj import Transformer
a=A.read(1,masked=True).filled(np.nan);b=B.read(1,masked=True).filled(np.nan);T=Transformer.from_crs(A.crs,B.crs,always_xy=True)
n=1000
for i0,j0 in [(int(a.shape[0]*f),int(a.shape[1]*g)) for f in (.2,.35,.5,.65,.8) for g in (.35,.6)]:
    w=a[i0:i0+n,j0:j0+n]
    if w.shape!=(n,n) or not np.isfinite(w).all():continue
    I,J=np.mgrid[i0:i0+n,j0:j0+n];x=A.transform.c+(J+.5)*A.res[0];y=A.transform.f-(I+.5)*A.res[1];X,Y=T.transform(x,y);col=(X-B.transform.c)/B.res[0]-.5;row=(B.transform.f-Y)/B.res[1]-.5
    if row.min()<0 or col.min()<0 or row.max()>b.shape[0]-1 or col.max()>b.shape[1]-1:continue
    best=None
    for dy in np.arange(-12,13,1.):
        for dx in np.arange(-12,13,1.):
            v=map_coordinates(b,[row[::12,::12]+dy,col[::12,::12]+dx],order=1,mode='constant',cval=np.nan);d=w[::12,::12]-v;q=np.nanstd(d-0*d)
            if np.isfinite(q) and (best is None or q<best[0]):best=(q,dy,dx)
    v=map_coordinates(b,[row+best[1],col+best[2]],order=1,mode='constant',cval=np.nan)
    if not np.isfinite(v).all():print(i0,j0,'gaps');continue
    d=w-v;d-=np.median(d);h={L:round(float(np.percentile(abs(d-gaussian_filter(d,L/2)),68)),2) for L in (6,20,60,200,600)};s=lambda z,l:round(float(np.median(np.rad2deg(np.arctan(abs(z[l//2:]-z[:-(l//2)])/l)))),2)
    print(i0,j0,'shift',best[1:],'SD %.2f'%d.std(),'68%% of difference below wavelength scale (m): %s'%h,'median slopes at 10 and 60 m',s(w,10),s(w,60),s(v,10),s(v,60),'relief SD %.1f'%w.std(),flush=True)
