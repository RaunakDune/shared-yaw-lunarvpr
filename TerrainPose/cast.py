"""Visible terrain points at 0.1-degree bearing intervals with lunar curvature."""
from pathlib import Path
from scipy.ndimage import map_coordinates
import json,numpy as np,sys
import rasterio
from concurrent.futures import ThreadPoolExecutor
base=Path.home()/'apollo_bench'
views=json.load(open(base/'views_a15/views.json'))
sites={v['station']:v for v in views if v['heading']==0}
stations=sorted(sites)
R=1737400.
bearings=np.arange(3600)*.1
tr=np.deg2rad(bearings)
def read(arr,y,x):
    return map_coordinates(arr,[np.array(y),np.array(x)],order=1,mode='constant',cval=np.nan)
def point(z,r,ground):
    gamma=r/R
    return np.arctan2((R+z)*np.cos(gamma)-(R+ground+1.6),(R+z)*np.sin(gamma))
def pick(z,r,ground):
    a=point(z,r,ground)
    j=np.where(np.isfinite(a),a,-np.inf).argmax(1)
    return np.stack((np.rad2deg(a[np.arange(len(j)),j]),r[j],z[np.arange(len(j)),j]),1)
def geo(site,r,t):
    phi,lon=np.deg2rad([site['lat'],site['lon']])
    g=r/R
    y=np.arcsin(np.sin(phi)*np.cos(g)+np.cos(phi)*np.sin(g)*np.cos(t))
    x=lon+np.arctan2(np.sin(t)*np.sin(g)*np.cos(phi),np.cos(g)-np.sin(phi)*np.sin(y))
    return (30-np.rad2deg(y))*512-1152-.5,np.rad2deg(x)*512-.5
if 'near' in sys.argv:
    with rasterio.open(base/'dtm/NAC_DTM_APOLLO15.TIF') as src:
        zmap=src.read(1,masked=True).filled(np.nan)
        print(src.shape,src.nodata,np.nanmin(zmap),np.nanmax(zmap))
    def near(name):
        s=sites[name]
        y=s['row']-.5; x=s['col']-.5
        h=read(zmap,[y],[x])[0]
        r=np.r_[np.arange(1.,350,1.),np.arange(350.,1400.,2.),np.arange(1400.,5000.,5.),np.arange(5000.,22000.,12.)]
        result=[]
        for t in np.array_split(tr[:,None],30):
            z=read(zmap,y-np.cos(t)*r/2,x+np.sin(t)*r/2)
            result.append(pick(z.astype('d'),r,h))
        p=np.concatenate(result)
        print(name,h,np.round(np.percentile(p[:,0],[0,50,100]),2),flush=True)
        return h,p
    with ThreadPoolExecutor(4) as pool:
        height,close=zip(*pool.map(near,stations))
    np.savez('near.npz',height=height,close=close,station=stations,latlon=[[sites[s]['lat'],sites[s]['lon']] for s in stations])
else:
    A=np.load('near.npz')
    elev=np.load('sldem.npy')
    def far(i):
        s=sites[stations[i]]
        y,x=geo(s,0.,0.)
        coarse=read(elev,[y],[x])[0]
        high=A['height'][i]
        print(stations[i],high,coarse,flush=True)
        r=np.r_[np.arange(60,1500,12.),np.arange(1500,8000,20.),np.arange(8000,45001,35.)]
        both=[];low=[]
        for t in np.array_split(tr[:,None],30):
            z=read(elev,*geo(s,r,t)).astype('d')
            both.append(pick(z[:,r>=500],r[r>=500],high))
            low.append(pick(z,r,coarse))
        return np.concatenate(both),np.concatenate(low)
    with ThreadPoolExecutor(4) as pool:
        distant,regional=map(np.stack,zip(*pool.map(far,range(9))))
    close=A['close']
    merged=np.where(distant[:,:,:1]>close[:,:,:1],distant,close)
    print('distant fraction',np.mean(distant[:,:,0]>close[:,:,0]),np.round(np.percentile(merged[:,:,0],[0,25,50,75,100]),2))
    assert np.isfinite(merged).all() and np.isfinite(regional).all()
    np.savez_compressed('maps.npz',**{k:A[k] for k in A.files},merged=merged,regional=regional)

