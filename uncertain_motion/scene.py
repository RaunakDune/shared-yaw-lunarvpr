"""Paired fixed-eye and moving-eye sweeps. Run from horizon_study/dense/ on the rendering host.
   python scene.py OUTDIR BLOCK...
Arm 0 repeats persistent/render.py (world-fixed texture) draw for draw. Arm 1 keeps the terrain, light, attitude, albedo,
gamma and noise and moves the optical centre with the body, perturbs the focal length and shifts the principal point."""
import sys,os,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
src=(HERE.parent/'persistent/render.py').read_text()
exec(compile(src.split('def station(j):')[0],'persistent-render','exec'))
BLOCKS=json.loads((HERE/'blocks.json').read_text())
import sites
def raster(mid):
    p=Path(os.environ.get('BANDS','../perspective'))/f'band{mid}.img'
    p=p if p.exists() else Path(f'../perspective/band{mid}.img')
    return np.memmap(p,mode='r',dtype='<i2',shape=(320,46080))
def setup(name):
    global sun,m
    b=BLOCKS[str(name)];m=int(name);mid,lon=b['center']
    rng=np.random.default_rng(740016+m)
    pts=[]
    while len(pts)<8:
        a,c=rng.uniform(-4800,4800,2)
        if all(np.hypot(a-x,c-y)>1700 for x,y in pts):pts.append((a,c))
    tr.mission=0;tr.local=None;tr.source=raster(mid)
    tr.positions=np.array([[mid,lon,*tr.shift(mid,lon,np.arctan2(a,c),np.hypot(a,c))] for a,c in pts])
    el=np.array(b['sun'],float)
    az=np.rad2deg(np.arccos(-np.tan(np.deg2rad(mid))*np.tan(np.deg2rad(el))))
    sun=np.c_[az,el]
R_=np.r_[np.arange(.45,32,.056),np.geomspace(32,1800,130),np.arange(1810,32001,64)]
def hits(z,local,ex,ey,up):
    # First intersections from an eye displaced east, north and up inside the 8 cm height field.
    r=R_;near=r<30.5
    eye=sample(local,.08,np.array([[ex]]),np.array([[ey]])).item()+1.6+up
    lev=np.deg2rad(np.arange(-660,381)/10);out=[]
    for a in np.array_split(np.arange(2880)[:,None]*np.pi/1440,12):
        x,y=np.sin(a)*r+ex,np.cos(a)*r+ey
        h=sample(z,80,x,y);h[:,near]=sample(local,.08,x[:,near],y[:,near])
        slope=np.arctan2((tr.R+h)*np.cos(r/tr.R)-tr.R-eye,(tr.R+h)*np.sin(r/tr.R))
        idx=np.stack([np.searchsorted(row,lev) for row in np.maximum.accumulate(slope,axis=1)])
        k=idx.clip(1,len(r)-1);i=np.arange(len(k))[:,None]
        l=slope[i,k-1];u=slope[i,k];t=((lev-l)/np.maximum(u-l,1e-10)).clip(0,1)
        out.append(np.where(idx<len(r),r[k-1]+t*(r[k]-r[k-1]),0))
    return np.concatenate(out).T.astype('f')
def station(j):
    rng=np.random.default_rng(52173+100*m+j)
    grid=tr.grid(j)[0];ref=reference(grid)
    dx,dy=rng.normal(0,25,2)
    y,x=np.indices(grid.shape,dtype='f')
    z=tr.remap(grid,x+dx/80,y-dy/80)
    z+=cv2.resize(rng.normal(size=(120,120)).astype('f'),z.shape)*1.1
    z-=z[405,405]
    local=surface(z,rng);D0=intersections(z,local)
    az0=rng.uniform(0,360);step=rng.choice([-15,15]);phase=rng.uniform(0,6.28)
    poses=[[az0+i*step+rng.normal(0,.45),-9+4*np.sin(i*.42+phase)+rng.normal(0,.7),
            5*np.sin(i*.67+phase)+rng.normal(0,1)] for i in range(24)]
    C=np.stack([tr.rotation(*p) for p in poses])
    near_alb=(1+.13*noise(rng,24)+.15*noise(rng,120)+.13*noise(rng,630)).clip(.4,1.7)
    far_alb=(1+.13*rng.normal(size=z.shape)).astype('f').clip(.4,1.7)
    # Nuisance draws have their own stream so arm 0 is unchanged.
    nu=np.random.default_rng(990100+100*m+j)
    rho=nu.uniform(.2,.6);wander=nu.normal(0,.12,(24,2));bob=nu.normal(0,.04,24)
    fscale=1+nu.normal(0,.01);pp=nu.normal(0,4,2)
    yaw=np.deg2rad([p[0] for p in poses])
    eye=np.c_[rho*np.sin(yaw)+wander[:,0],rho*np.cos(yaw)+wander[:,1],bob]
    cache=[hits(z,local,*e) for e in eye]
    us=np.arange(512)-255.5
    def rayset(f,cx,cy):
        xx,yy=np.meshgrid((us-cx)/f,(-us-cy)/f)
        return np.stack([xx,yy,np.ones_like(xx)],-1).astype('f')
    raysets=[rayset(tr.F,0,0),rayset(tr.F*fscale,*pp)]
    for l,light in enumerate(sun):
        light=light.copy()
        if j%2:light[0]=360-light[0]
        lit=lighting(local,.08,z,light);distant=lighting(z,80,z,light)
        random=np.random.default_rng(119301+m*100+j)
        E=[[],[]];F=[[],[]];dig=[hashlib.sha256(),hashlib.sha256()]
        for i,R in enumerate(C):
            gamma=random.uniform(.85,1.15);N=random.normal(0,2.1,(512,512)).astype('f');random.integers(0,800,2)
            for k in [0,1]:
                a,b,c=np.moveaxis(raysets[k]@R.astype('f').T,2,0)
                phi=np.arctan2(a,c);theta=np.arctan2(b,np.hypot(a,c))
                D=cache[i] if k else D0
                d=D[np.rint(660+np.rad2deg(theta)*10).astype(int).clip(0,1040),np.rint(phi*1440/np.pi).astype(int)%2880]
                X=d*np.sin(phi)+(eye[i,0] if k else 0);Y=d*np.cos(phi)+(eye[i,1] if k else 0)
                inside=(d<32) if not k else (d<30.5)
                def project(g,h):return np.where(inside,tr.remap(g,400+X/.08,400-Y/.08),tr.remap(h,405+X/80,405-Y/80))
                im=np.where(d>0,255*(np.clip(project(lit,distant)*project(near_alb,far_alb)/255,0,1)**gamma),0)
                im=np.clip(cv2.GaussianBlur(im,(5,5),1.)+N,0,255).astype('uint8')
                dig[k].update(im.tobytes())
                e,f=observe(im,i%4==0)
                if e is not None:E[k].append(e)
                F[k].append(f)
        np.savez_compressed(OUT/f'obs{m}_{j}_{l}.npz',C=C,edge=E,L0=links(F[0]),L1=links(F[1]),sun=light,eye=eye,rho=rho,
                  fscale=fscale,pp=pp,digest=[h.hexdigest() for h in dig],site=tr.positions[j],shift=[dx,dy])
    return ref
def main():
    global OUT
    OUT=Path(sys.argv[1]).resolve();OUT.mkdir(exist_ok=True)
    for name in sys.argv[2:]:
        setup(name)
        with Pool(8) as pool:bank=np.stack(pool.map(station,range(8)))
        np.savez_compressed(OUT/f'bank{m}.npz',bank=bank)
        edges=np.stack([np.load(OUT/f'obs{m}_{j}_{l}.npz')['edge'] for j in range(8) for l in range(len(sun))]).reshape(8,len(sun),2,6,96,2)
        A=edges.reshape(-1,96,2);vis=A[:,:,1].mean(1);P=np.zeros((len(A),8,3,4),'f');ok=np.where(vis>=.1)[0]
        for start in range(0,len(ok),80):
            ids=ok[start:start+80];r=scene.d.run(bank[:,:,None],A[ids],tr.F);score=r[...,0].copy()
            for k in range(3):
                top=score.argmax(2);t=np.take_along_axis(r,top[:,:,None,None],axis=2)[:,:,0]
                P[ids,:,k]=np.stack([t[...,0],top*.5,t[...,1],t[...,2]],2)
                np.put_along_axis(score,(top[:,:,None]+np.arange(-14,15))%720,-np.inf,axis=2)
        np.savez_compressed(OUT/f'pose{m}.npz',P=P.reshape(*edges.shape[:3],6,8,3,4),vis=vis.reshape(*edges.shape[:3],6))
        print(m,'done',len(ok),'usable of',len(A),flush=True)
if __name__=='__main__':main()
