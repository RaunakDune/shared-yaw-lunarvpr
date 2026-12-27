"""Ground around Surveyor 3 and Surveyor 7: the LROC NAC terrain model in 5 m cells where it exists, SLDEM2015 elsewhere and beyond 8 km. No picture is read.
   python surveyor_ground.py 3 NAC_DTM_APOLLO12.TIF SLDEM.npy TOP_LAT FIRST_ROW FIRST_COL LEFT_LON OUT.npz        python surveyor_ground.py 7 NAC_DTM_SURVEYOR7.TIF SLDEM.npy ...
SLDEM.npy holds rows of a tile with 512 samples per degree in meters, from FIRST_ROW below TOP_LAT and FIRST_COL east of LEFT_LON.
Coordinates of the landers in the mean Earth system, as listed by the LROC team: Surveyor 3 at 3.0163 S, 336.5820 E, Surveyor 7 at 40.9810 S, 348.4870 E."""
import sys,numpy as np,rasterio
from rasterio.windows import Window
from scipy.ndimage import map_coordinates,gaussian_filter,distance_transform_edt
R=1737400.;W=sys.argv[1];C={'3':(-3.0163,336.5820),'7':(-40.9810,348.4870)}[W];E=np.load(sys.argv[3],mmap_mode='r');T,r0,c0,L=map(float,sys.argv[4:8])
def globe(x,y):
    la,lo=np.deg2rad(C);g=np.hypot(x,y)/R;t=np.arctan2(x,y);b=np.arcsin(np.sin(la)*np.cos(g)+np.cos(la)*np.sin(g)*np.cos(t));return np.rad2deg(b),np.rad2deg(lo+np.arctan2(np.sin(t)*np.sin(g)*np.cos(la),np.cos(g)-np.sin(la)*np.sin(b)))
def sldem(la,lo,o=1):r,c=(T-la)*512-r0-.5,(lo-L)*512-c0-.5;assert r.min()>=0 and r.max()<=E.shape[0]-1 and c.min()>=0 and c.max()<=E.shape[1]-1,(r.min(),r.max(),c.min(),c.max(),E.shape);i,j=int(r.min())-2,int(c.min())-2;i,j=max(i,0),max(j,0);return map_coordinates(np.array(E[i:int(r.max())+4,j:int(c.max())+4],'f8'),[r-i,c-j],order=o,mode='nearest')
v=(np.arange(3200)-1599.5)*5.;X,Y=np.meshgrid(v,-v);la,lo=globe(X,Y);n=rasterio.open(sys.argv[2]);p=n.crs.to_dict();lat1=np.deg2rad(p.get('lat_ts',0.));lon0=p.get('lon_0',0.);print('projection',p,'cell',n.res)
x=(np.deg2rad((lo-lon0+180)%360-180))*R*np.cos(lat1)-p.get('x_0',0.);y=np.deg2rad(la)*R;c=(x-n.bounds.left)/n.res[0]-.5;w=(n.bounds.top-y)/n.res[1]-.5;a=n.read(1).astype('f8');bad=~np.isfinite(a)|(a<-1e30)|(a==(n.nodata if n.nodata is not None else np.nan));s=max(.4*5/n.res[0],0.);k=(~bad).astype('f8');a=gaussian_filter(np.where(bad,0,a),s)/np.maximum(gaussian_filter(k,s),1e-3);z=map_coordinates(a,[w,c],order=1,mode='constant',cval=0);ok=map_coordinates(k,[w,c],order=1,mode='constant',cval=0)>.999
l=sldem(la,lo,3);d=z-l;print('NAC share %.3f'%ok.mean(),'NAC minus SLDEM median %.1f SD %.2f'%(np.median(d[ok]),d[ok].std()),'correlation %.5f'%np.corrcoef(z[ok],l[ok])[0,1])
for q in ((0,1),(1,0),(0,-1),(-1,0)):print('SLDEM moved by 60 m',q,'SD %.2f'%np.std((z-np.roll(l,(q[0]*12,q[1]*12),(0,1)))[ok]))
D=np.where(ok,d,0);g=gaussian_filter(D,120.);h=gaussian_filter(ok.astype('f8'),120.);b=np.where(h>.02,g/np.maximum(h,1e-3),np.median(d[ok]));t=np.clip(distance_transform_edt(ok)*5/40,0,1);out=(l+b)*(1-t)+np.where(ok,z,0)*t;f=(np.arange(601)-300)*120.;FX,FY=np.meshgrid(f,-f);far=sldem(*globe(FX,FY))+np.median(d[ok]);base=np.median(out);np.savez_compressed(sys.argv[8],z=(out-base).astype('f4'),far=(far-base).astype('f4'),nac=np.packbits(t>=1));print('height at the lander %.1f'%(out-base)[1599:1601,1599:1601].mean(),'range',round((out-base).min()),round((out-base).max()))
