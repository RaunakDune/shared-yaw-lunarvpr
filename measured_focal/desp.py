"""Shared-Yaw on Apollo 15 photographs and DESPINA renders, with the photographs at their own focal length. Needs the feature archives of ApolloStudy.
   python desp.py ARCHIVE_DIR old|scan     Run where match.py, controls.py, fit_tilt.py and the compiled operators of ApolloStudy are."""
import os,sys
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent;os.chdir(sys.argv[1]);sys.path.insert(0,'.');KIND=sys.argv[2];sys.argv=sys.argv[:1]
try:import threadpoolctl
except ImportError:import types,contextlib;sys.modules['threadpoolctl']=types.SimpleNamespace(threadpool_limits=lambda **k:contextlib.nullcontext())
src=Path('rank.py').read_text(encoding='utf-8-sig').split('Q = np.load("query.npz")')[0];exec(src)
FQ=np.load(HERE/'focal.npz')[f'{KIND}15'].astype(float);NOM=128/np.tan(np.deg2rad(24.5));assert list(np.load(HERE/'focal.npz')['frame15'])==list(np.load('labels.npz')['frame'].astype(str))
grid=np.arange(-24.25,24.5,.5)
def profile(edge,F):
    """Elevation profile on the common half-degree grid, one focal length per image (pixels at 256 columns)."""
    out=np.empty((len(edge),98),'f')
    for i,(e,g) in enumerate(zip(edge,F)):
        a=np.rad2deg(np.arctan((np.arange(256)-127.5)/g));out[i]=interp1d(a,(128-e)*f/g,fill_value='extrapolate')(grid)*np.cos(np.deg2rad(grid))
    return np.ascontiguousarray(out)
def camera(edge,F,n,op):
    h=profile(edge,F);out=np.empty((len(h)-n,n,len(d),7) if op=='ridge' else (len(h)-n,n,len(d)),'f');fn=getattr(ct.CDLL('./'+op+'49.so'),op);fn.restype=None
    fn(ct.c_void_p(h.ctypes.data),n,len(h)-n,ct.c_void_p(out.ctypes.data));return horizon(out.transpose(3,0,1,2)) if op=='ridge' else out
def bands(b,F,n):
    step=49/20;g=(np.arange(20)-9.5)*step;b=b.astype('f');b-=b[:n].mean(0);out=np.empty_like(b)
    for i,v in enumerate(F):out[i]=interp1d(np.rad2deg(np.arctan((np.arange(20)-9.5)*12.8/v)),b[i],axis=1,fill_value='extrapolate')(g)
    b=out/np.maximum(1e-6,np.linalg.norm(out,axis=-1,keepdims=True));S=[]
    for i in range(4):
        B=b[:,i].copy();s=[(B[n:,max(k,0):min(20,20+k)].reshape(len(B)-n,-1)@B[:n,max(-k,0):min(20,20-k)].reshape(n,-1).T)/min(20,20-abs(k)) for k in range(-12,13)];S.append(interp1d(np.arange(-12,13)*step,np.stack(s,-1))(d).astype('f'))
    return np.stack(S)
Q=np.load('query.npz');R=np.load('despina.npz');n=len(R['edge']);F=np.r_[np.full(n,NOM),FQ/2];P=np.concatenate([R['profile'],Q['profile']]);A=camera(P,F,n,'attitude');H=camera(P,F,n,'ridge');old=np.load('despina_scores.npz');lab=np.load('labels.npz');out={}
for k in ['v2nv','v2ot','v1s0nv','v1s1nv','v1s2nv']:
    G=combine(bands(np.concatenate([R['bands_'+k],Q['bands_'+k]]),F,n));out[k+'_global']=Q[k]@R[k].T
    for a,v in dict(corrected=M(G+A),shared=M(G+H),independent=M(G)+M(A),bands=M(G)).items():
        out[f'{k}_{a}']=v
        if KIND=='old':print(k,a,'largest difference from the archive %.2e'%abs(v-old[f'{k}_{a}']).max(),'same top view %.3f'%(v.argmax(1)==old[f'{k}_{a}'].argmax(1)).mean())
out={k:v for k,v in out.items()};hit={k:int((lab['refstation'][v.argmax(1)]==lab['station']).sum()) for k,v in out.items()}
np.savez_compressed(HERE/f'data/despina_{KIND}.npz',station=lab['station'],refstation=lab['refstation'],pan=lab['pan'],**{k:v.astype('f4') for k,v in out.items()})
if KIND=='old':print(hit)
print(KIND,'done')
