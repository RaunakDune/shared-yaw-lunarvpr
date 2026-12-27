"""Terrain of the Artemis candidate regions on the south polar stereographic grid (x toward 90 E, y toward 0 E).  python terrain.py OUT ID...
polar{i}.npz   truth: 5 m shape-from-shading model of Bertone et al.    map: the LOLA model it started from (truth minus the published difference), both as differences of 5 mm steps
far{i}.npz     20 m LOLA model to 33 km       wide.npz   240 m LOLA model to 400 km"""
import sys,glob,numpy as np,rasterio
from pathlib import Path
from rasterio.windows import from_bounds
SRC=Path(__file__).resolve().parent/'src';NAMES={0:'Amundsen_Rim',1:'Nobile_Rim_2',2:'Haworth',3:'Faustini_Rim_A',4:'deGerlache_Rim_2',5:'Connecting_Ridge_Extension',6:'Connecting_Ridge',7:'Nobile_Rim_1',8:'Peak_Near_Shackleton',10:'Leibnitz_Beta_Plateau',11:'Malapert_Massif',12:'deGerlache_Kocher_Massif'}
def crop(d,x,y,half):w=from_bounds(x-half,y-half,x+half,y+half,d.transform).round_offsets().round_lengths();a=d.read(1,window=w,boundless=True,fill_value=np.nan,masked=False).astype('f4');a[~np.isfinite(a)|(a<-3e4)]=np.nan;return a
def pack(a):
    """Second differences, which compress well."""
    a=a.astype('i4').copy();a[1:]-=a[:-1].copy();a[:,1:]-=a[:,:-1].copy();return a.astype('i2') if abs(a).max()<32768 else a
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True)
    if not (out/'wide.npz').exists():np.savez_compressed(out/'wide.npz',z=np.round(crop(rasterio.open(SRC/'lola/LDEM_60S_240MPP_ADJ.TIF'),0,0,400800.)*2).astype('i2'),half=400800.,step=240.)
    L=rasterio.open(SRC/'lola/LDEM_80S_20MPP_ADJ.TIF')
    for i in map(int,sys.argv[2:]):
        f=lambda k:rasterio.open(glob.glob(str(SRC/f'sfs/A3CLR22_{i}_*GLD{k}_005.tif'))[0]);E=f('ELEV');b=E.bounds;x,y=(b.left+b.right)/2,(b.bottom+b.top)/2;t=crop(E,x,y,8000.);q=crop(f('DIFF'),x,y,8000.);m=t-q;lit=crop(f('MASK'),x,y,8000.)>0;far=crop(L,x,y,33000.);base=float(np.nanmedian(t));assert not np.isnan(t).any() and not np.isnan(m).any()
        print(i,NAMES[i],(x,y),'model minus map: SD %.2f m, 5 to 95%% %.2f to %.2f m, never lit %.1f%%, relief %.0f m'%(np.std(q),*np.percentile(q,[5,95]),100*np.mean(~lit),np.ptp(t)),flush=True);h=lambda z:pack(np.round(np.round((z-base)*1000).astype('i4')/5.).astype('i4'))
        np.savez_compressed(out/f'polar{i}.npz',truth=h(t),map=h(m),lit=np.packbits(lit,axis=1),base=base,center=[x,y],name=NAMES[i]);np.savez_compressed(out/f'far{i}.npz',far=pack(np.round((far-base)*4).astype('i4')))
