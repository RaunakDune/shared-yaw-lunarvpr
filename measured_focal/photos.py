"""Single photographs: the unchanged terrain solver on the archived sky contours, at three focal lengths.  python photos.py REPO SOLVER_DIR old|magazine|scan...
Writes data/photos_{focal}.npz with one score per photograph and candidate for the original processed frames and for the best available input (film calibration where it exists)."""
import sys,os
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent;REPO=Path(sys.argv[1]).resolve();os.chdir(sys.argv[2])
sys.path[:0]=[str(REPO/'transfer'),str(REPO.parent.parent/'transfer')];from solver_api import run
FOC=np.load(HERE/'focal.npz');OLD=256/np.tan(np.deg2rad(24.5))
def score(T,E,f):
    out=np.full((len(E),len(T)),np.nan)
    for v in np.unique(f):
        ix=np.flatnonzero(f==v)
        for a in range(0,len(ix),64):out[ix[a:a+64]]=run(T[:,:,None],E[ix[a:a+64]],float(v))[...,0].max(2)
    return out
for kind in sys.argv[3:]:
    out={}
    for m in (15,16,17):
        p=REPO/('TerrainPose' if m==15 else f'apollo{m}');M=np.load(p/'maps.npz');T=M['merged' if m==15 else 'regional'][:,:,0];d=np.load(p/('labels.npz' if m==15 else 'validation.npz'));names=[str(s) for s in M['station']];f=FOC[f'{kind}{m}'].astype(float);rect=FOC[f'rectified{m}'];assert list(FOC[f'frame{m}'])==list(d['frame'].astype(str))
        plain=np.load((p if (p/'observations.npz').exists() else REPO.parent.parent/'dem_pose')/'observations.npz')['edge'] if m==15 else d['nominal_edge'];best=plain.copy()
        if m>15:best[d['has']]=d['film_edge'];assert (rect==d['has']).all()
        if kind=='old':g=np.full(len(f),OLD)
        else:                                                      # crop scale of the processed version of rectified frames
            import json;g=f.copy();R={}
            for l in open(Path.home()/'apollo_bench/processed/processing.jsonl'):r=json.loads(l);R[r['frame']]=r
            s=dict(zip(FOC['scale_missions'].tolist(),FOC['scale'].tolist()))[m];g=np.where(rect,[61.1*s*512/(R[x]['side']-2*R[x]['inset_px']) for x in d['frame'].astype(str)],f)
        out.update({f'best{m}':score(T,best,f),f'processed{m}':score(T,plain,g),f'vis_best{m}':best[:,:,1].mean(1),f'vis_processed{m}':plain[:,:,1].mean(1),f'truth{m}':[names.index(str(s)) for s in d['station']],f'station{m}':d['station'],f'frame{m}':d['frame']})
        if kind=='old':
            for a in ('processed','best'):z=out[f'{a}{m}'];ok=(out[f'vis_{a}{m}']>=.1)&((z==z.max(1,keepdims=True)).sum(1)==1);print(m,a,int((ok&(z.argmax(1)==out[f'truth{m}'])).sum()),'of',len(z))
    np.savez_compressed(HERE/f'data/photos_{kind}.npz',**out);print(kind,'done',flush=True)
