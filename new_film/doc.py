"""Skylines of every unused photograph, and which photographs of a set repeat each other, with the code used for all film before. Run from dense/ with NEWFILM, CAMERA_OFFSET and MEASURED_FOCAL set. No map or station position is read.
   python doc.py      reads wanted.json, sets.json and src/processed, writes data/doc.npz and data/keep.json"""
import os,sys,json
from pathlib import Path
NF=Path(os.environ['NEWFILM']).resolve();MF=Path(os.environ['MEASURED_FOCAL']).resolve();sys.argv=sys.argv[:1];__file__=str(MF/'newfilm.py')
exec(compile((MF/'newfilm.py').read_text().split("\nif __name__=='__main__':")[0],'newfilm','exec'))
def distinct(k):
    """Photographs of one set without repeats: of two that were taken at most three frames apart, share their matches without a change of position and differ by less than 15 degrees, the one with the longer skyline stays."""
    L,M,N,q=one(k);n=len(k);drop=set();R=q['R'];g=np.asarray(q['group'])
    for a in range(n):
        for b in range(a+1,n):
            fa,fb=frames[k[a]].split('-'),frames[k[b]].split('-')
            if fa[1]==fb[1] and int(fb[2])-int(fa[2])<=3 and g[a]==g[b] and a not in drop and b not in drop:
                t=np.rad2deg(np.arccos(np.clip((np.trace(R[a].T@R[b])-1)/2,-1,1)))
                if t<15:drop.add(b if length[k[a]]>=length[k[b]] else a)
    return [i for j,i in enumerate(k) if j not in drop],g.tolist()
if __name__=='__main__':
    J=json.loads((NF/'sets.json').read_text())['sets'];log={}
    for l in open(NF/'src/processed/processing.jsonl'):
        r=json.loads(l)
        if 'side' in r:log[r['frame']]=r
    want={f for s in J for f in s['frames']};fr=[f for f in sorted(want) if f in log and (NF/f'src/processed/{f}HR.png').exists()];images=np.stack([cv2.imread(str(NF/f'src/processed/{f}HR.png'),0) for f in fr]);assert images.shape[1:]==(512,512);mis=np.array([int(f[2:4]) for f in fr])
    focal=np.array([LENS*SCALE[m]*512/(log[f]['side']-2*log[f]['inset_px']) for m,f in zip(mis,fr)]);med={m:np.median(focal[mis==m]) for m in set(mis.tolist())};odd=np.array([abs(f/med[m]-1)>.05 for f,m in zip(focal,mis)])
    with Pool(24) as p:grids=np.array(p.map(lattice,images,chunksize=8))
    kinds=['grid'];cc.images,cc.grids,cc.kinds=images,grids,['grid']*len(images);cc.focals=np.zeros(len(images))
    with Pool(24) as p:edge=np.stack([v[0] for v in p.map(cc.photo,range(len(images)),chunksize=8)])
    frames=fr;length=(edge[...,1]>.1).sum(1)
    with Pool(24) as p:desc=p.map(features,range(len(images)),chunksize=8)
    at={f:i for i,f in enumerate(fr)};T=[(s['set'],[at[f] for f in s['frames'] if f in at and length[at[f]]>0 and not odd[at[f]]]) for s in J];T=[t for t in T if t[1]]
    with Pool(24) as p:D=p.map(distinct,[np.array(t[1]) for t in T],chunksize=1)
    keep={str(t[0]):[fr[i] for i in d[0]] for t,d in zip(T,D)};(NF/'data/keep.json').write_text(json.dumps(keep));(NF/'data/linked.json').write_text(json.dumps({str(t[0]):dict(frames=[fr[i] for i in t[1]],group=d[1]) for t,d in zip(T,D)}))
    np.savez_compressed(NF/'data/doc.npz',frames=fr,edge=edge,f=focal,odd=odd,mission=mis,image=images,length=length,missing=sorted(want-set(fr)));print(len(want),'wanted',len(fr),'photographs, odd crops',int(odd.sum()),'with a skyline',int((length>0).sum()),'kept',sum(map(len,keep.values())),'in',len(keep),'sets, at least three in',sum(len(v)>2 for v in keep.values()),flush=True)
