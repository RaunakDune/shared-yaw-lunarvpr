"""Apollo photographs without their reseau marks. Run from dense/ with NEWFILM, SUNDIR, CAMERA_OFFSET and MEASURED_FOCAL set.   python clean_film.py OUT      writes OUT/doc.npy (the frames of ../new_film/data/doc.npz) and OUT/TAG.npy for the panoramas of ../sun_heading/film"""
import os,sys
from pathlib import Path
OUT=Path(sys.argv[1]).resolve();MF=Path(os.environ['MEASURED_FOCAL']).resolve();sys.argv=sys.argv[:1];__file__=str(MF/'newfilm.py')
exec(compile((MF/'newfilm.py').read_text().split("\nif __name__=='__main__':")[0],'newfilm','exec'))
def clear(im):return cv2.inpaint(im,masks.mask_grid(lattice(im),'grid'),3,cv2.INPAINT_NS)
if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True);F=[(Path(os.environ['NEWFILM'])/'data/doc.npz','doc')]+[(p,p.stem.replace('image_','')) for p in sorted((Path(os.environ['SUNDIR'])/'film').glob('*.npz')) if p.stem.startswith(('image_','eva2_'))]
    for p,t in F:
        with Pool(8) as q:np.save(OUT/f'{t}.npy',np.stack(q.map(clear,np.load(p)['image'],chunksize=4)))
        print(t,flush=True)
