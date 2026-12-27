"""Skylines, links and correspondences of the unscored Apollo 12 panoramas, with the code used for all film before. No map or station is read. Also stores the photographs of every set for sunnet.py.
   Run from dense/ with CAMERA_OFFSET and MEASURED_FOCAL set.  python film2.py eva2 | images"""
import os,sys
from pathlib import Path
SUN=Path(__file__).resolve().parent;MF=Path(os.environ['MEASURED_FOCAL']).resolve();MODE=sys.argv[1];sys.argv=sys.argv[:1];__file__=str(MF/'newfilm.py')
exec(compile((MF/'newfilm.py').read_text().split("\nif __name__=='__main__':")[0],'newfilm','exec'))
def two(g):return pairs([desc[i] for i in g])
def find(f):
    for p in (Path.home()/f'apollo_bench/img/{f}.png',SUN/f'src/processed/{f}HR.png'):
        if p.exists():return p
    raise FileNotFoundError(f)
def crop_log():
    o={}
    for p in (Path.home()/'apollo_bench/processed/processing.jsonl',SUN/'src/processed/processing.jsonl'):
        for l in open(p):
            r=json.loads(l)
            if 'side' in r:o[r['frame']]=r
    return o
if __name__=='__main__':
    (SUN/'film').mkdir(exist_ok=True)
    if MODE=='eva2':
        P=json.loads((SUN/'pans.json').read_text())['panoramas'];log=crop_log();fr=[[f"{p['magazine']}-{i}" for i in range(p['first'],p['last']+1)] for p in P];flat=[f for q in fr for f in q];images=np.stack([cv2.imread(str(find(f)),0) for f in flat]);assert images.shape[1:]==(512,512)
        side=np.array([log[f]['side'] for f in flat],float);focal=np.array([LENS*SCALE[12]*512/(log[f]['side']-2*log[f]['inset_px']) for f in flat]);odd=abs(focal/np.median(focal)-1)>.05;print('focal length %.1f to %.1f, crops of another size'%(focal.min(),focal.max()),[flat[i] for i in np.flatnonzero(odd)])
        with Pool(8) as p:grids=np.array(p.map(lattice,images))
        cc.images,cc.grids,cc.kinds=images,grids,['grid']*len(images);cc.focals=np.zeros(len(images));b=np.r_[0,np.cumsum([len(q) for q in fr])]
        with Pool(8) as p:edge=np.stack([v[0] for v in p.map(cc.photo,range(len(images)))]);desc=p.map(features,range(len(images)))
        with Pool(8) as p:R=p.map(two,[np.arange(b[i],b[i+1]) for i in range(len(P))],chunksize=1)
        for i,(p,(L,M)) in enumerate(zip(P,R)):k=slice(b[i],b[i+1]);np.savez_compressed(SUN/f"film/eva2_{p['panorama']}.npz",edge=edge[k],f=focal[k],L=L,M=M,frames=fr[i],image=images[k]);print(p['panorama'],p['name'],len(fr[i]),'frames',len(L),'links',flush=True)
    else:
        images,f,g,fr,gr=newset()
        for i,k in enumerate(gr):np.savez_compressed(SUN/f'film/image_new_{i}.npz',image=images[k],frames=[fr[j] for j in k])
        for m in (15,16,17):
            images,f0,grids,frames,groups=load(m)
            for i,k in enumerate(groups):np.savez_compressed(SUN/f'film/image_known{m}_{i}.npz',image=images[k],frames=[str(frames[j]) for j in k])
        print('photographs stored')
