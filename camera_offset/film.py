"""Apollo panoramas: camera calibration from the reseau marks, correspondences, and both kinds of link. Run from dense/.
   python film.py 11 12 14 15 16 17
Frames of 11, 12 and 14 come from the same processed 512 pixel set as the nominal frames of 15 to 17. No map or station label is read here."""
import sys,json
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'verify'),str(ROOT/'persistent'),'../semantic','../cast_shadow','.']
exec((ROOT/'verify/measure_rotation.py').read_text().split('def render(j)')[0])
sys.path.insert(0,str(HERE));import offset
src=(HERE/'scene.py').read_text();exec('def matches(a,b):'+src.split('def matches(a,b):')[1].split('def motion(rng,yaw):')[0].replace('sl.match','s.match'))
NOMINAL=256/np.tan(np.deg2rad(24.5));LENS=61.1        # mm, Zeiss data sheet of the Biogon f/5.6-60 mm
def marks(im):
    """Pitch of the 10 mm reseau crosses in pixels, on a 0.1 pixel grid, and the strength of the pattern (../semantic/film.py)."""
    a=im.astype('f')
    def bar(ax):z=np.minimum(np.roll(a,-2,ax),np.roll(a,2,ax))-a;return sum(np.roll(z,t,1-ax) for t in range(-7,8))/15
    r=np.minimum(bar(0),bar(1)).clip(0,22);c=np.maximum.reduce([np.roll(r,t,0) for t in (-1,0,1)]);c=np.maximum.reduce([np.roll(c,t,1) for t in (-1,0,1)]);q=np.arange(224,289);k=np.arange(-2,3);best=(-1,)
    for p in np.arange(90,102.01,.1):
        pos=np.rint(q[:,None]+p*k).astype(int);z=c[pos].sum(1)[:,pos].sum(2);i,j=np.unravel_index(z.argmax(),z.shape);v=(float(z[i,j]),float(q[j]),float(q[i]),float(p))
        if v[0]>best[0]:best=v
    return best
def load(m):
    if m>=15:
        tr.setup(m);im,f,_=s.d.data(m);g=np.load(f'../semantic/scene{m}.npz')['grids'][0];lab=np.load('../dem_pose/labels.npz' if m==15 else f'../apollo{m}/validation.npz');fr=[str(x) for x in lab['frame']];groups=[]
        for p in np.unique(lab['pan']):q=np.where(lab['pan']==p)[0];groups.append(q[np.argsort(lab['frame'][q])])
        return im,np.asarray(f,float),g,fr,groups
    sys.path.insert(0,'../semantic');from film import lattice
    pans=[p for p in json.load(open('../apollo16/pans_final.json')) if p['mission']==m];fr=[x for p in pans for x in p['frames']];im=np.stack([cv2.imread(str(Path.home()/'apollo_bench/img'/(x+'.png')),0) for x in fr]);assert im.shape[1:]==(512,512)
    with Pool(24) as p:g=np.array(p.map(lattice,im))
    b=np.r_[0,np.cumsum([len(p['frames']) for p in pans])];return im,np.full(len(fr),NOMINAL),g,fr,[np.arange(b[i],b[i+1]) for i in range(len(pans))]
def one(g):
    L,M=pairs([desc[i] for i in g]);N,q=offset.links(len(g),L,M);return L,M,N,q
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):
        images,f0,grids,frames,groups=load(m);rect=abs(f0-512*60/54)<1
        with Pool(24) as p:K=np.array(p.map(marks,images))
        mag=np.array([x.split('-')[1] for x in frames]);good=(K[:,0]>=22)&~rect;f=np.where(rect,512*LENS/54,np.nan)
        for a in np.unique(mag):
            z=(mag==a)&~rect
            if z.any():w=good&(mag==a);f[z]=LENS/10*np.median(K[w if w.sum()>=5 else good,3])
        out=dict(lengths=[len(g) for g in groups],frames=frames,order=np.concatenate(groups),pitch=K[:,3],strength=K[:,0],f=f,f0=f0,rectified=rect)
        for tag,focal in [('nom',f0),('cal',f)]:
            with Pool(24) as p:desc=p.map(features,range(len(images)))
            with Pool(24) as p:R=p.map(one,groups,chunksize=1)
            for i,(L,M,N,q) in enumerate(R):out.update({f'{tag}_L{i}':L,f'{tag}_N{i}':N,f'{tag}_g{i}':q['g'],f'{tag}_sd{i}':q['sd'],f'{tag}_rel{i}':q['rel'],f'{tag}_R{i}':q['R'],f'{tag}_n{i}':len(M)})
        np.savez_compressed(HERE/f'data/film{m}.npz',**out);print(m,len(images),'frames',len(groups),'panoramas',flush=True)
