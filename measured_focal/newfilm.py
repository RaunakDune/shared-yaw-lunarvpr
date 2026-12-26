"""Film to numbers for the filter: masked skylines, focal length and both kinds of link. Run from dense/.  python newfilm.py SET...
SET known15|known16|known17  the 52 scored panoramas     SET new  every panorama that no study has scored and whose station has a published position
No map or station label is read here."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;CO=Path(__import__('os').environ['CAMERA_OFFSET']).resolve();ARGS=sys.argv[1:]
__file__=str(CO/'film.py');src=(CO/'film.py').read_text().split("if __name__=='__main__':")[0].replace("HERE=Path(__file__).resolve().parent;ROOT=HERE.parent","CODE=Path(__file__).resolve().parent;ROOT=CODE.parent").replace("sys.path.insert(0,str(HERE));import offset","sys.path.insert(0,str(CODE));import offset").replace("(HERE/'scene.py')","(CODE/'scene.py')")
exec(src)
import collect as cc
from film import lattice
FOCAL=np.load(HERE/'focal.npz');SCALE=dict(zip(FOCAL['scale_missions'].tolist(),FOCAL['scale'].tolist()))
def newset():
    P=json.loads((HERE/'panoramas.json').read_text());log={}
    for p in (Path.home()/'apollo_bench/processed/processing.jsonl',HERE.parent/'src/processed/processing.jsonl'):
        if p.exists():
            for l in open(p):
                r=json.loads(l)
                if 'side' in r:log[r['frame']]=r
    fr=[f for q in P for f in q['frames']];im=[]
    for f in fr:
        a=Path.home()/f'apollo_bench/img/{f}.png';b=HERE.parent/f'src/processed/{f}HR.png';im.append(cv2.imread(str(a if a.exists() else b),0))
    im=np.stack(im);assert im.shape[1:]==(512,512);mis=[int(f[2:4]) for f in fr];f=np.array([LENS*SCALE[m]*512/(log[x]['side']-2*log[x]['inset_px']) for m,x in zip(mis,fr)])
    with Pool(24) as p:g=np.array(p.map(lattice,im))
    b=np.r_[0,np.cumsum([len(q['frames']) for q in P])];return im,f,g,fr,[np.arange(b[i],b[i+1]) for i in range(len(P))]
if __name__=='__main__':
    for tag in ARGS:
        if tag=='new':images,focal,grids,frames,groups=newset();kinds=['scan']
        else:m=int(tag[5:]);images,f0,grids,frames,groups=load(m);assert list(FOCAL[f'frame{m}'])==list(frames);kinds=['scan','magazine']
        cc.images,cc.grids,cc.kinds=images,grids,['grid']*len(images);cc.focals=np.zeros(len(images))
        with Pool(24) as p:edge=np.stack([v[0] for v in p.map(cc.photo,range(len(images)))])
        out=dict(frames=frames,lengths=[len(g) for g in groups],order=np.concatenate(groups),edge=edge)
        for k in kinds:
            if tag!='new':focal=FOCAL[f'{k}{m}'].astype(float)
            with Pool(24) as p:desc=p.map(features,range(len(images)))
            with Pool(24) as p:R=p.map(one,groups,chunksize=1)
            out[f'f_{k}']=focal
            for i,(L,M,N,q) in enumerate(R):out.update({f'{k}_L{i}':L,f'{k}_N{i}':N,f'{k}_g{i}':q['g']})
        np.savez_compressed(HERE/f'data/film_{tag}.npz',**out);print(tag,len(images),'frames',len(groups),'panoramas',flush=True)
