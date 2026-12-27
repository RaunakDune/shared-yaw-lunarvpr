"""Chang'e 3: eight panoramas from the rover Yutu and from the lander, against the LROC terrain model of the site.
   python ce3.py prepare      skylines of the wide photographs built by ce3_views.py, from the original dense/ tools, no map
   python ce3.py ground       terrain around the lander: NAC model with 5 m cells, LDEM 128 beyond it
   python ce3.py score        scores (needs polnet_*.pt and config.json)"""
import os,sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;MODE=sys.argv[1];D=HERE/'data/ce3';LANDER=(44.1214,340.4884);SUNDIR=Path(os.environ.get('SUNDIR',HERE.parent/'sun_heading')).resolve()
def globe(x,y):
    import numpy as np
    la,lo=np.deg2rad(LANDER);g=np.hypot(x,y)/1737400.;t=np.arctan2(x,y);b=np.arcsin(np.sin(la)*np.cos(g)+np.cos(la)*np.sin(g)*np.cos(t));return np.rad2deg(b),np.rad2deg(lo+np.arctan2(np.sin(t)*np.sin(g)*np.cos(la),np.cos(g)-np.sin(la)*np.sin(b)))
if MODE=='prepare':
    sys.argv=sys.argv[:1];CO=Path(os.environ['CAMERA_OFFSET']).resolve();__file__=str(CO/'scene.py');exec(compile((CO/'scene.py').read_text().split('\ndef station(j):')[0],'scene','exec'))
    for i in range(8):
        o=dict(np.load(D/f'ce3_{i}.npz'));K=np.unpackbits(o['cover'],axis=2).astype(bool);E=[]
        for im,k in zip(o['image'],K):
            e=observe(im,True)[0]
            for c,u in enumerate(18+5*np.arange(96)):
                v=int(np.clip(round(e[c,0]),0,511));up=k[max(0,v-12):max(1,v-4),max(0,u-2):u+3]      # sky must have been photographed right above the edge
                if not up.all():e[c,1]=0
            E.append(e)
        np.savez_compressed(D/f'obs_{i}.npz',edge=np.array(E),R=o['R'],yaw=o['yaw'],sun=o['sun'],psi=o['psi'],place=o['place'],name=o['name']);print(i,o['name'],'columns with a skyline %.2f'%(np.array(E)[:,:,1]>=.1).mean(),flush=True)
elif MODE=='ground':
    import numpy as np,rasterio
    from scipy.ndimage import map_coordinates,gaussian_filter
    v=(np.arange(3200)-1599.5)*5.;X,Y=np.meshgrid(v,-v);la,lo=globe(X,Y);r=rasterio.open(Path(os.environ['FLAT'])/'src/NAC_DTM_CHANGE3.TIF');a=r.read(1).astype('f8');a[a<-1e30]=np.nan;x=1737400*np.cos(np.deg2rad(44))*np.deg2rad(lo%360-180);y=1737400*np.deg2rad(la);col=(x-r.bounds.left)/r.res[0]-.5;row=(r.bounds.top-y)/r.res[1]-.5
    L=np.memmap(HERE/'src/band44.img',mode='r',dtype='<i2',shape=(320,46080));band=lambda la,lo:map_coordinates(L[:,int(338*128):int(343*128)].astype('f8')*.5,[(44+1.25-la)*128-.5,(lo%360-338)*128-.5],order=1,mode='nearest')
    nac=map_coordinates(np.nan_to_num(a,nan=-1e5),[row,col],order=1,mode='constant',cval=-1e5);bad=(nac<-2e4)|(map_coordinates(np.isnan(a).astype('f4'),[row,col],order=1,mode='constant',cval=1)>0);l=band(la,lo);d=np.where(bad,0,nac-l);k=(~bad).astype('f4');s=120.;bias=gaussian_filter(d,s)/np.maximum(gaussian_filter(k,s),1e-3);med=np.median((nac-l)[~bad]);bias=np.where(gaussian_filter(k,s)>.02,bias,med);z=np.where(bad,l+bias,nac);f=(np.arange(281)-140)*240.;FX,FY=np.meshgrid(f,-f);far=band(*globe(FX,FY))+med;base=np.median(z)
    np.savez_compressed(D/'ground.npz',z=(z-base).astype('f4'),far=(far-base).astype('f4'),nac=~bad);print('NAC share %.2f'%(~bad).mean(),'NAC minus LDEM median %.1f m, SD %.1f'%(med,np.std((nac-l)[~bad])),'height at the lander %.1f m'%z[1599:1601,1599:1601].mean())
