"""Ground around the Apollo stations on one metric grid per mission: the NAC terrain model where it exists, SLDEM2015 elsewhere, matched at the seam.
   MEASURED_FOCAL=... STUDIES=~/galatea/horizon_study python amaps.py MISSION...     writes apollo/ground{mission}.npz. No photograph is read."""
import os,sys,json,ast
from pathlib import Path
HERE=Path(__file__).resolve().parent;MF=Path(os.environ['MEASURED_FOCAL']).resolve();HS=Path(os.environ['STUDIES']).expanduser().resolve();ARGS=sys.argv[1:];sys.argv=['x',str(MF.parent/'src')];sys.path.insert(0,str(MF))
import numpy as np,cv2
from maps import nac,SITES,SRC,R
from regional import TOP
from scipy.ndimage import map_coordinates,gaussian_filter
N=8192;CELL={11:2.,12:2.,14:2.,15:2.,16:2.,17:4.};TOPS={**{m:TOP[m] for m in (11,12,14)},15:(30.,1152,0,0.),16:(0.,3584,6784,0.),17:(30.,4096,14592,0.)};DEM={**{m:SRC/f'sldem/sldem{m}.npy' for m in (11,12,14)},15:HS/'dem_pose/sldem.npy',16:HS/'apollo16/sldem.npy',17:HS/'apollo17/sldem.npy'}
def table(p):t=ast.parse((HS/p).read_text(encoding='utf-8-sig'));return next(ast.literal_eval(n.value) for n in t.body if getattr(getattr(n,'targets',[None])[0],'id','')=='sites')
def stations(m):
    """Every candidate used in ../measured_focal or in the studies before it: name -> latitude, longitude."""
    if m in (11,12,14):K=np.load(MF/'maps.npz');return {str(n):list(map(float,s)) for n,s in zip(K[f'name{m}'],K[f'site{m}'])}
    if m==15:o=np.load(HS/'dem_pose/maps.npz');s={str(n).split('-')[1]:list(map(float,v)) for n,v in zip(o['station'],o['latlon'])}
    else:s={k:list(v) for k,v in table(f'apollo{m}/terrain.py').items()}
    return {**s,**SITES.get(str(m),{})}
def globe(c,x,y):
    """Latitude and longitude in degrees of points x east and y north of the center c."""
    la,lo=np.deg2rad(c);g=np.hypot(x,y)/R;t=np.arctan2(x,y);b=np.arcsin(np.sin(la)*np.cos(g)+np.cos(la)*np.sin(g)*np.cos(t));return np.rad2deg(b),np.rad2deg(lo+np.arctan2(np.sin(t)*np.sin(g)*np.cos(la),np.cos(g)-np.sin(la)*np.sin(b)))
def local(c,s):
    la,lo=np.deg2rad(c);a,b=np.deg2rad(s);d=b-lo;g=np.arccos(np.clip(np.sin(la)*np.sin(a)+np.cos(la)*np.cos(a)*np.cos(d),-1,1)) if abs(a-la)+abs(d)>1e-9 else 0.;t=np.arctan2(np.sin(d)*np.cos(a),np.cos(la)*np.sin(a)-np.sin(la)*np.cos(a)*np.cos(d));return [g*R*np.sin(t),g*R*np.cos(t)]
def full(v):q=np.arange(N,dtype='f')*256/(N-1);return cv2.remap(v.astype('f'),*np.meshgrid(q,q),cv2.INTER_LINEAR)
if __name__=='__main__':
    (HERE/'apollo').mkdir(exist_ok=True)
    for m in map(int,ARGS):
        S=stations(m);c=S['LM'];st=CELL[m];v=np.linspace(-1,1,257)*(N-1)/2*st;X,Y=np.meshgrid(v,-v);la,lo=globe(c,X,Y);T=TOPS[m];E=np.load(DEM[m],mmap_mode='r');sr=lambda la,lo:((T[0]-la)*512-T[1]-.5,(lo-T[3])*512-T[2]-.5)
        row,col=sr(la,lo);i0,j0=int(row.min())-4,int(col.min())-4;W=np.array(E[i0:int(row.max())+5,j0:int(col.max())+5]).astype('f');base=np.float32(np.median(W));Z=cv2.remap(W-base,full(col-j0),full(row-i0),cv2.INTER_CUBIC)
        z,index=nac(m);r,q=index([la,lo]);I,J=full(r),full(q);A=cv2.remap(np.nan_to_num(z-base,nan=0.).astype('f'),J,I,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0);ok=cv2.remap(np.isfinite(z).astype('f'),J,I,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)>.999;D=np.where(ok,A-Z,0).astype('f');k=ok.astype('f');s=600/st/8;d8,k8=(cv2.resize(x,(N//8,N//8),interpolation=cv2.INTER_AREA) for x in (D,k));g=gaussian_filter(d8,s);w=gaussian_filter(k8,s);bias=cv2.resize((g/np.maximum(w,1e-6)*w/(w+.02)).astype('f'),(N,N),interpolation=cv2.INTER_LINEAR);t=np.clip(cv2.distanceTransform(ok.astype('uint8'),cv2.DIST_L2,3)*st/40,0,1).astype('f');out=(Z+bias)*(1-t)+np.where(ok,A,0)*t
        f=np.arange(-400,401)*120.;x,y=np.meshgrid(f,-f);a,b=globe(c,x,y);far=map_coordinates(E,[*sr(a,b)],order=1,mode='nearest').astype('f')-base;P={n:local(c,s) for n,s in S.items()}
        np.savez(HERE/f'apollo/ground{m}.npz',ground=out.astype('f'),nac=(t>=1),far=far,cell=st,name=list(P),site=np.array(list(P.values())));print(m,'cell',st,'share from NAC %.2f'%ok.mean(),'NAC minus SLDEM %.1f m, SD %.1f'%(np.median((A-Z)[ok]),(A-Z)[ok].std()),{n:(np.round(p).astype(int).tolist(),bool((t>=1)[int(round((N-1)/2-p[1]/st)),int(round((N-1)/2+p[0]/st))])) for n,p in P.items()},flush=True)
