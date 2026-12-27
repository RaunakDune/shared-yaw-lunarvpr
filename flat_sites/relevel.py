"""Second pass over image links. At a flat site every view's own skyline is nearly level, so a link that would tip the skyline of one view against the next by more than LIMIT degrees is false.
   python relevel.py DATADIR PATTERN...     adds R_clean and group_clean to obs or gear files (needs CAMERA_OFFSET)"""
import os,sys
import numpy as np
from pathlib import Path
from multiprocessing import Pool
ARGS=sys.argv[1:];sys.argv=sys.argv[:1];sys.path.insert(0,str(Path(os.environ.get('CAMERA_OFFSET',Path(__file__).resolve().parent.parent/'camera_offset')).resolve()))
import offset
from locate import level,line
LIMIT=12.
def own(edge,f):
    """Rotation that levels each view with nothing but its own skyline, or None."""
    out=[];u=18+5*np.arange(96)
    for i,(e,g) in enumerate(zip(edge,np.broadcast_to(f,len(edge)))):
        k=line(e,g)
        if k.sum()<30:out.append(None);continue
        r=np.c_[(u-255.5)/g,-(e[:,0]-255.5)/g,np.ones(96)];r/=np.linalg.norm(r,axis=1,keepdims=True);out.append(level(r[k]))
    return out
def clean(n,L,M,edge,f):
    Q=own(edge,f);bad=set()
    for rnd in range(3):
        k=lambda X:np.array([(int(a),int(b)) not in bad for a,b in X[:,:2]],bool) if len(X) else np.zeros(0,bool);s=offset.solve(n,L[k(L)],M[k(M)] if len(M) else M);new=set();P={(int(a),int(b)) for a,b in L[k(L)][:,:2]}|{(int(a),int(b)) for a,b in np.unique(M[k(M)][:,:2],axis=0)}
        for i,j in P:
            if Q[i] is None or Q[j] is None or s['group'][i]!=s['group'][j]:continue
            z=[offset.pair(s['R'][i],s['R'][j],s['e'][i],s['e'][j],m[:,2:5].astype(float),m[:,5:8].astype(float),s['g'],s['rel']) for m in [M[(M[:,0]==i)&(M[:,1]==j)]] if len(m)>=5]
            X=s['R'][i].T@(z[0][0] if z else s['R'][j]);up=Q[i]@X@Q[j].T@np.array([0,1.,0])
            if np.rad2deg(np.arccos(np.clip(up[1],-1,1)))>LIMIT:new.add((i,j))
        if not new:break
        bad|=new
    return s,len(bad)
def one(f):
    d=dict(np.load(f));fo=d['f'] if 'f' in d else 600.;s,b=clean(len(d['edge']),d['L'],d['M'].astype(float),d['edge'],fo);d.update(R_clean=s['R'],group_clean=s['group'],g_clean=s['g'],dropped=b);np.savez_compressed(f,**d);return f.name,b,len(np.unique(s['group']))
if __name__=='__main__':
    F=sorted(q for p in ARGS[1:] for q in Path(ARGS[0]).glob(p))
    with Pool(int(os.environ.get('P','20'))) as p:
        for r in p.imap_unordered(one,F,chunksize=1):
            if r[1] or r[2]>1:print(r,flush=True)
    print(len(F),'files')
