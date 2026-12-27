"""Terrain around the Chandrayaan-3 lander: the LROC NAC model with 5 m cells, and the 240 m LOLA model beyond it.  python ch3_ground.py NAC.TIF LOLA.TIF OUT.npz
The differences between the NAC heights and the LOLA heights are smoothed over 600 m and added to LOLA where the NAC model has gaps."""
import sys,numpy as np,rasterio
from rasterio.windows import Window
from scipy.ndimage import map_coordinates,gaussian_filter
R=1737400.;LANDER=(-69.3741,32.32)
def globe(x,y):
    la,lo=np.deg2rad(LANDER);g=np.hypot(x,y)/R;t=np.arctan2(x,y);b=np.arcsin(np.sin(la)*np.cos(g)+np.cos(la)*np.sin(g)*np.cos(t));return np.rad2deg(b),np.rad2deg(lo+np.arctan2(np.sin(t)*np.sin(g)*np.cos(la),np.cos(g)-np.sin(la)*np.sin(b)))
def polar(la,lo,lat0,lon0):
    """South polar stereographic with true scale at lat0."""
    r=R*(1+np.sin(np.deg2rad(abs(lat0))))*np.tan(np.pi/4+np.deg2rad(la)/2);d=np.deg2rad(lo-lon0);return r*np.sin(d),r*np.cos(d)
def sample(r,x,y,scale):
    c=(x-r.bounds.left)/r.res[0]-.5;w=(r.bounds.top-y)/r.res[1]-.5;c0,c1=max(0,int(c.min())-3),min(r.width,int(c.max())+4);r0,r1=max(0,int(w.min())-3),min(r.height,int(w.max())+4);a=r.read(1,window=Window(c0,r0,c1-c0,r1-r0)).astype('f8');bad=~np.isfinite(a)|(a<-1e30)|(a==(r.nodata if r.nodata is not None else np.nan));a=np.where(bad,0,a)*scale;f=lambda u,v:map_coordinates(u,[w-r0,c-c0],order=1,mode='constant',cval=v);return f(a,0),f(bad.astype('f4'),1)>1e-3
v=(np.arange(3200)-1599.5)*5.;X,Y=np.meshgrid(v,-v);la,lo=globe(X,Y);nac=rasterio.open(sys.argv[1]);lola=rasterio.open(sys.argv[2]);pass
z,bad=sample(nac,*polar(la,lo,-69.3,32.3),1.);sc=1.;l,_=sample(lola,*polar(la,lo,-90,0),sc);f=(np.arange(281)-140)*240.;FX,FY=np.meshgrid(f,-f);far,fb=sample(lola,*polar(*globe(FX,FY),-90,0),sc)
d=z-l;med=np.median(d[~bad]);print('NAC share %.3f'%(~bad).mean(),'NAC minus LOLA median %.1f SD %.2f'%(med,np.std(d[~bad])),'correlation %.5f'%np.corrcoef(z[~bad],l[~bad])[0,1])
for s in ((0,1),(1,0),(0,-1),(-1,0)):
    q=np.roll(l,(s[0]*48,s[1]*48),(0,1));print('LOLA moved by 240 m',s,'SD %.2f'%np.std((z-q)[~bad]))
k=(~bad).astype('f4');w=gaussian_filter(k,120.);b_=np.where(w>.02,gaussian_filter(np.where(bad,0,d),120.)/np.maximum(w,1e-3),med);z=np.where(bad,l+b_,z);base=np.median(z);q=np.rint((z-base)*50).astype('i4');dd=np.diff(np.diff(q,axis=0,prepend=0),axis=1,prepend=0);assert abs(dd[1:,1:]).max()<32000 or print(abs(dd).max());np.savez_compressed(sys.argv[3],z=dd.astype('i4'),far=(far+med-base).astype('f4'),nac=np.packbits(~bad));print('height range',(z-base).min(),(z-base).max(),'at the lander',(z-base)[1599:1601,1599:1601].mean())
