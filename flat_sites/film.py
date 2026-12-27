"""Skylines, links and correspondences of the 29 panoramas of ../measured_focal, one file each, for relevel.py and locate.py. No map or station is read.
   Run from dense/ with CAMERA_OFFSET and MEASURED_FOCAL set.  python film.py OUTDIR new|known15|known16|known17..."""
import os,sys
from pathlib import Path
MF=Path(os.environ['MEASURED_FOCAL']).resolve();DST=Path(sys.argv[1]).resolve();SETS=sys.argv[2:];sys.argv=sys.argv[:1];__file__=str(MF/'newfilm.py')
exec(compile((MF/'newfilm.py').read_text().split("\nif __name__=='__main__':")[0],'newfilm','exec'))
def two(g):L,M=pairs([desc[i] for i in g]);return L,M
if __name__=='__main__':
    DST.mkdir(exist_ok=True)
    for tag in SETS:
        if tag=='new':images,focal,grids,frames,groups=newset()
        else:m=int(tag[5:]);images,f0,grids,frames,groups=load(m);assert list(FOCAL[f'frame{m}'])==list(frames);focal=FOCAL[f'scan{m}'].astype(float)
        cc.images,cc.grids,cc.kinds=images,grids,['grid']*len(images);cc.focals=np.zeros(len(images));old=np.load(MF/f'data/film_{tag}.npz')
        with Pool(24) as p:edge=np.stack([v[0] for v in p.map(cc.photo,range(len(images)))])
        print(tag,'skylines equal to the archive',float(abs(edge-old['edge']).max()),'focal',float(abs(focal-old['f_scan']).max()))
        with Pool(24) as p:desc=p.map(features,range(len(images)))
        with Pool(24) as p:R=p.map(two,groups,chunksize=1)
        for i,(g,(L,M)) in enumerate(zip(groups,R)):np.savez_compressed(DST/f'{tag}_{i}.npz',edge=edge[g],f=focal[g],L=L,M=M,frames=[frames[k] for k in g])
        print(tag,len(groups),'panoramas',flush=True)
