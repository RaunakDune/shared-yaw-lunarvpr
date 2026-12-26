"""Post hoc. The frozen rule gives each magazine one focal length, but Apollo 14 scans come in two scales. Here every frame takes the scale of its own crosses. Run from dense/.
   python posthoc_focal.py 11 12 14 15 16 17"""
from pathlib import Path
HERE=Path(__file__).resolve().parent;__file__=str(HERE/'film.py')
exec((HERE/'film.py').read_text().split("if __name__=='__main__':")[0])
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):
        images,f0,grids,frames,groups=load(m);d=np.load(HERE/f'data/film{m}.npz');assert list(d['frames'])==list(frames)
        own=(d['strength']>=40)&~d['rectified']&(d['pitch']>=93)&(d['pitch']<=100.5);focal=np.where(own,d['pitch']*LENS/10,d['f'])
        with Pool(24) as p:desc=p.map(features,range(len(images)))
        with Pool(24) as p:R=p.map(one,groups,chunksize=1)
        out=dict(lengths=d['lengths'],own=own,f=focal)
        for i,(L,M,N,q) in enumerate(R):out.update({f'L{i}':L,f'N{i}':N,f'g{i}':q['g']})
        np.savez_compressed(HERE/f'data/frame_scale{m}.npz',**out);print(m,'frames with their own scale',int(own.sum()),'of',len(own),flush=True)
