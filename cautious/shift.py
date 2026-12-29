"""Cosines on photographs that differ from those of the training in ways the networks have never seen.   GALATEA=repository python shift.py KIND OUT WEIGHTS DATA SET_MODE BLOCK...      writes data/images_OUT.KIND_SET_MODE.npz in the format of ../galatea2/describe.py
Every visit, old or new, has one look, drawn for itself: its severity is uniform between 0 (as rendered) and 1. All ranges at severity 1 are round numbers. None was compared with a photograph from the Moon or with a score on one.
  tone    gamma between 1/3 and 3, contrast down to a quarter, brightness, light that falls off toward one side
  detail  lost sharpness (Gaussian blur up to 5 pixels), local contrast enhancement with sharpening, noise, strong JPEG compression
  frame   the picture is cut to as little as half its width and turned by up to 25 degrees, and up to four large flat shapes hide part of it, the same ones in every photograph of the visit
  mix     all three, each with a severity of its own
  hard    all three at severity 1. About a fifth of the places are still found
  wreck   the same twice over, which leaves little to recognize
  clean   nothing"""
import sys,os
from pathlib import Path
H=Path(__file__).resolve().parent;G2=Path(os.environ.get('GALATEA2',H.parent/'galatea2')).resolve();KIND,OUT,W,DATA,TAG=sys.argv[1:6];BL=sys.argv[6:];DATA=Path(DATA).resolve();sys.argv=['describe.py',OUT,W];sys.path.insert(0,str(G2))
from describe import *
import zlib
from multiprocessing import Pool
def tone(rng,s):
    g=3**(s*rng.uniform(-1,1));c=1-s*rng.uniform(0,.75);b=s*rng.uniform(-.3,.3);a=rng.uniform(0,2*np.pi);d=s*rng.uniform(0,.8);u=np.linspace(-1,1,512)
    ramp=(1-d*(1+(np.cos(a)*u[None]+np.sin(a)*u[:,None])/2**.5)/2).astype('f')
    def f(x,r):y=(x/255.)**g*ramp;m=y.mean();return np.clip(255*(m+(y-m)*c+b*(1-c)),0,255)
    return f
def detail(rng,s):
    k=rng.integers(3);sd=5*s*rng.uniform(0,1)*(k==0);clip=1+s*7*rng.uniform(0,1);sh=2*s*rng.uniform(0,1);n=40*s*rng.uniform(0,1)*(k!=1);size=rng.uniform(0,2);q=int(round(90-80*s*rng.uniform(0,1)))
    def f(x,r):
        y=x.astype('f')
        if sd>.3:y=cv2.GaussianBlur(y,(0,0),sd)
        if k==1:y=cv2.createCLAHE(clip,(8,8)).apply(np.clip(y,0,255).astype('uint8')).astype('f');y=y+sh*(y-cv2.GaussianBlur(y,(0,0),2.))
        if n>1:
            e=r.normal(size=(512,512)).astype('f')
            if size>.4:e=cv2.GaussianBlur(e,(0,0),size);e/=e.std()
            y=y+n*e
        return cv2.imdecode(cv2.imencode('.jpg',np.clip(y,0,255).astype('uint8'),[cv2.IMWRITE_JPEG_QUALITY,q])[1],0)
    return f
def frame(rng,s):
    z=1+s*rng.uniform(0,1);t=25*s*rng.uniform(-1,1);v=[]
    for _ in range(rng.integers(0,5)):
        r=512*rng.uniform(.08,.35)*s;c=rng.uniform(0,512,2);c[1]=512-abs(rng.normal(0,170));m=rng.integers(3,9);a=np.sort(rng.uniform(0,2*np.pi,m));v.append(((c+r*rng.uniform(.5,1,(m,1))*np.stack([np.cos(a),np.sin(a)],1)).astype(np.int32),float(rng.choice([rng.uniform(0,40),rng.uniform(150,255)]))))
    def f(x,r):
        M=cv2.getRotationMatrix2D((255.5,255.5),t,z*(np.cos(np.deg2rad(abs(t)))+np.sin(np.deg2rad(abs(t)))));y=cv2.warpAffine(np.clip(x,0,255).astype('uint8'),M,(512,512),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT)
        for p,g in v:cv2.fillPoly(y,[p],g)
        return y
    return f
KINDS={'tone':(tone,),'detail':(detail,),'frame':(frame,),'mix':(tone,frame,detail),'hard':(tone,frame,detail),'wreck':(tone,frame,detail)*2,'clean':()}
def look(job):
    """All photographs of one visit in its look."""
    d,b,j=job;rng=np.random.default_rng([990000,zlib.crc32(KIND.encode()),int(b),j,d=='map']);L=[f(rng,1. if KIND in ('hard','wreck') else rng.random()) for f in KINDS[KIND]];o=[]
    for p in sorted((DATA/d/'frames').glob(f'{b}_{j}_*.jpg'),key=lambda p:int(p.stem.split('_')[2])):
        x=cv2.imread(str(p),0)
        for f in L:x=f(x,rng)
        o.append(np.clip(x,0,255).astype('uint8'))
    return np.stack(o)
if __name__=='__main__':
    n={b:len(np.load(DATA/f'query/sites{b}.npz')['sites']) for b in BL};jobs=[(d,b,j) for b in BL for j in range(n[b]) for d in ('map','query')]
    with Pool(int(os.environ.get('CORES',12))) as p:I=dict(zip(jobs,p.map(look,jobs,chunksize=2)))
    if W=='show':
        for r,b in enumerate(BL):cv2.imwrite(f'/tmp/shift_{KIND}_{b}.jpg',np.vstack([np.hstack([cv2.resize(I['map',b,j][3],(256,256)),cv2.resize(I['query',b,j][3],(256,256))]) for j in range(4)]))
        sys.exit()
    net=network(W);res={};hit=[]
    for b in BL:
        R=[see(net,I['map',b,j])[0] for j in range(n[b])];Y=np.full((n[b],24),np.nan,'f4')
        for j in range(n[b]):y=np.load(DATA/f'map/ref{b}_{j}.npz')['yaw'];Y[j,:len(y)]=y
        for j in range(n[b]):
            Q,w=see(net,I['query',b,j]);c=np.full((n[b],len(Q),24),np.nan,'f4')
            for k,a in enumerate(R):c[k,:,:len(a)]=(Q@a.T).cpu().numpy()
            res.update({f'{b}_{j}_cosine':c,f'{b}_{j}_old':Y,f'{b}_{j}_weight':w.cpu().numpy()});s=np.nanmax(np.nan_to_num(c,nan=-9),2);w=w.cpu().numpy();hit.append(((s*w).mean(1).argmax()==j,s.max()))
    (H/'data').mkdir(exist_ok=True);np.savez_compressed(H/f'data/images_{OUT}.{KIND}_{TAG}.npz',**res);print(OUT,KIND,TAG,len(hit),'places, all photographs: first %d, mean largest cosine %.3f'%tuple(np.array(hit).sum(0)/[1,len(hit)]),flush=True)
