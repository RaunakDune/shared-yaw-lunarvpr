"""Sweeps with resolved foreground, seen by a camera held off the turning axis. Run from the original dense/ tools.
   python scene.py OUTDIR BLOCK...
Arm 0 keeps the optical center fixed. Arm 1 carries it around the observer. Terrain, light, attitudes, albedo and noise are shared.
The ground within 6.4 m has 1 cm cells, out to 32 m 8 cm cells, and beyond that 80 m cells of the orbital product."""
import sys,os,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
src=(HERE.parent/'persistent/render.py').read_text()
exec(compile(src.split('def station(j):')[0],'persistent-render','exec'))
BLOCKS=json.loads((HERE/'blocks.json').read_text())
def raster(mid):
    p=Path(os.environ.get('BANDS','../perspective'))/f'band{mid}.img'
    p=p if p.exists() else Path(f'../perspective/band{mid}.img')
    return np.memmap(p,mode='r',dtype='<i2',shape=(320,46080))
def setup(name):
    global sun,m
    b=BLOCKS[str(name)];m=int(name);mid,lon=b['center'];rng=np.random.default_rng(840016+m);pts=[]
    while len(pts)<8:
        a,c=rng.uniform(-4800,4800,2)
        if all(np.hypot(a-x,c-y)>1700 for x,y in pts):pts.append((a,c))
    tr.mission=0;tr.local=None;tr.source=raster(mid)
    tr.positions=np.array([[mid,lon,*tr.shift(mid,lon,np.arctan2(a,c),np.hypot(a,c))] for a,c in pts])
    el=np.array(b['sun'],float);az=np.rad2deg(np.arccos(-np.tan(np.deg2rad(mid))*np.tan(np.deg2rad(el))));sun=np.c_[az,el]
# ---------------------------------------------------------------- ground
FN,FS=641,.01          # half width in cells and cell size of the fine grid
def white(rng,n,size):return cv2.resize(rng.normal(size=(n,n)).astype('f'),(size,size),interpolation=cv2.INTER_CUBIC)
def features(z,st,rng,rocks,craters,dmin,dmax,clear):
    """Add rocks and craters with cumulative density k D^-2 per square meter between dmin and dmax (diameter, m)."""
    n=len(z);mid=n//2;area=(n*st)**2;Y,X=np.ogrid[:n,:n]
    for k,rock in [(craters,False),(rocks,True)]:
        lo,hi=dmin*(2 if not rock else 1),dmax*(4 if not rock else 1)
        for _ in range(rng.poisson(k*(lo**-2-hi**-2)*area)):
            D=(lo**-2-rng.uniform()*(lo**-2-hi**-2))**-.5;w=D/2/st;i,j=rng.uniform(0,n,2)
            if np.hypot(i-mid,j-mid)*st<clear+D:continue
            c=int(2*w+2);a=slice(max(0,int(i)-c),min(n,int(i)+c+1));b=slice(max(0,int(j)-c),min(n,int(j)+c+1))
            d=np.hypot((X[:,b]-j)*rng.uniform(.75,1.35),Y[a]-i)/w
            if rock:dz=D*rng.uniform(.25,.55)*np.sqrt(np.maximum(0,1-d*d))
            else:
                f=rng.uniform(.03,.17)      # degraded depth to diameter ratio
                dz=D*f*(.25*np.exp(-((d-1.05)/.2)**2)-np.maximum(0,1-d*d))
            z[a,b]+=dz.astype('f')
def ground(z,rng):
    """8 cm and 1 cm height fields. Relief below 0.3 m wavelength has about 8 degrees of RMS slope per octave."""
    u=np.arange(-400,401)*.08;x,y=np.meshgrid(u,-u);r=np.hypot(x,y);local=sample(z,80,x,y);base=local.copy()
    k=.0035*10**rng.uniform(-.5,.5);c=.04*10**rng.uniform(-.3,.3)
    local+=.055*white(rng,16,801)+.019*white(rng,67,801)+.006*white(rng,330,801)+.004*white(rng,801,801);features(local,.08,rng,k,c,.16,1.2,1.)
    local=base+(local-base)*np.clip((31-r)/5,0,1)
    v=np.arange(-FN+1,FN)*FS;x,y=np.meshgrid(v,-v);fine=cv2.remap(local,(400+x/.08).astype('f'),(400-y/.08).astype('f'),cv2.INTER_CUBIC);b=fine.copy();n=2*FN-1
    for L in (.32,.16,.08,.04):fine+=np.tan(np.deg2rad(8))*L/(2*np.pi)*1.4*white(rng,int(n*FS/L*2),n)
    features(fine,FS,rng,k,c,.03,.25,.5)
    q=np.maximum(abs(x),abs(y));fine=b+(fine-b)*np.clip((6.3-q)/.5,0,1)
    return local.astype('f'),fine.astype('f')
def height3(z,local,fine,x,y):
    # Double precision matters. R + h in single precision rounds heights to 12.5 cm.
    h=sample(z,80,x,y).astype('d');q=np.maximum(abs(x),abs(y));a=q<31.9;h[a]=sample(local,.08,x[a],y[a]);b=q<6.35;h[b]=sample(fine,FS,x[b],y[b]);return h
def light_fine(z,local,fine,light):
    az,el=np.deg2rad(light);a,b=np.sin(az),np.cos(az);n=2*FN-1;v=np.arange(-FN+1,FN)*FS;x,y=np.meshgrid(v,-v);x=x.astype('f');y=y.astype('f')
    dy,dx=np.gradient(fine,FS);nx=-dx;ny=dy;inc=((nx*a+ny*b)*np.cos(el)+np.sin(el))/np.sqrt(1+nx*nx+ny*ny);hor=np.full_like(fine,-1.)
    for d in np.r_[np.geomspace(.012,60,58),np.geomspace(80,28000,30)]:
        X=x+a*d;Y=y+b*d;H=sample(z,80,X,Y) if d>45 else None
        if d<=45:
            H=sample(local,.08,X,Y)
            if d<12.7:w=np.maximum(abs(X),abs(Y))<6.39;F=sample(fine,FS,X,Y);H=np.where(w,F,H)
            w=np.maximum(abs(X),abs(Y))>31.9
            if w.any():H=np.where(w,sample(z,80,X,Y),H)
        np.maximum(hor,(H-fine)/d-d/2/tr.R,out=hor)
    t=np.clip((el-np.arctan(hor))/np.deg2rad(.266),-1,1);vis=.5+(np.arcsin(t)+t*np.sqrt(np.maximum(0.,1-t*t)))/np.pi
    return (4+246*np.maximum(0,inc)**.61*(.04+.96*vis)).astype('f')
# ---------------------------------------------------------------- rays
RR=np.r_[np.arange(.45,6.6,.012),np.arange(6.6,32,.05),np.geomspace(32,1800,130),np.arange(1810,32001,64)]
AZ=.05;EL=.05
def table(z,local,fine,eye,yaw):
    """First intersections in a 76 degree sector around the heading, from an eye (east, north, height above datum)."""
    lev=np.deg2rad(np.arange(-66,38,EL));A=np.deg2rad(yaw-38+np.arange(int(76/AZ))*AZ);out=[]
    for a in np.array_split(A[:,None],6):
        h=height3(z,local,fine,np.sin(a)*RR+eye[0],np.cos(a)*RR+eye[1])
        s=np.arctan2((tr.R+h)*np.cos(RR/tr.R)-tr.R-eye[2],(tr.R+h)*np.sin(RR/tr.R));e=np.maximum.accumulate(s,axis=1)
        idx=np.stack([np.searchsorted(row,lev) for row in e]);k=idx.clip(1,len(RR)-1);i=np.arange(len(k))[:,None];l=s[i,k-1];u=s[i,k]
        t=((lev-l)/np.maximum(u-l,1e-10)).clip(0,1);out.append(np.where(idx<len(RR),RR[k-1]+t*(RR[k]-RR[k-1]),0))
    return np.concatenate(out).astype('f')
def matches(a,b):
    """Ratio-test correspondences exactly as sweep_links.match forms them, before any rotation is fitted."""
    if a is None or b is None or min(len(a[0]),len(b[0]))<4:return None
    x,p=a;y,q=b;keep={}
    for t in cv2.BFMatcher().knnMatch(p,q,k=2):
        if len(t)<2:continue
        u,v=t
        if u.distance<.82*v.distance and np.linalg.norm(x[u.queryIdx]-y[u.trainIdx])>.04:
            if u.trainIdx not in keep or keep[u.trainIdx].distance>u.distance:keep[u.trainIdx]=u
    if len(keep)<4:return None
    return x[[u.queryIdx for u in keep.values()]],y[list(keep)]
def pairs(desc):
    """Rotation-only links for steps of one and two around the closed sweep, and all correspondences."""
    n=len(desc);L=[];M=[]
    for st in (1,2):
        for i in range(n):
            j=(i+st)%n;a,b=min(i,j),max(i,j);p=sl.match(desc[a],desc[b])
            if p is not None:L.append(np.r_[a,b,p])
            q=matches(desc[a],desc[b])
            if q is not None:M.append(np.c_[np.full(len(q[0]),a),np.full(len(q[0]),b),q[0],q[1]])
    return np.array(L).reshape(-1,13),np.concatenate(M).astype('f') if M else np.zeros((0,8),'f')
def motion(rng,yaw):
    """Optical center of a camera held against the chest. The offset is a body dimension, not a fit to any photograph."""
    rho=rng.uniform(.2,.9);side=np.deg2rad(rng.normal(0,12));y=np.deg2rad(yaw)+side;n=len(yaw)
    walk=np.cumsum(rng.normal(0,.03,(n,2)),0);walk-=walk.mean(0)
    e=np.c_[rho*np.sin(y),rho*np.cos(y)]+walk+rng.normal(0,.04,(n,2))
    return np.c_[e,rng.uniform(1.35,1.7)+rng.normal(0,.03,n)],rho,np.rad2deg(side)
def station(j):
    rng=np.random.default_rng(62173+100*m+j);grid=tr.grid(j)[0];ref=reference(grid);dx,dy=rng.normal(0,25,2);y,x=np.indices(grid.shape,dtype='f')
    z=tr.remap(grid,x+dx/80,y-dy/80);z+=cv2.resize(rng.normal(size=(120,120)).astype('f'),z.shape)*1.1;z-=z[405,405]
    local,fine=ground(z,rng);datum=float(local[400,400]);n=24
    az0=rng.uniform(0,360);step=rng.choice([-15,15]);phase=rng.uniform(0,6.28)
    poses=np.array([[az0+i*step+rng.normal(0,.45),-9+4*np.sin(i*.42+phase)+rng.normal(0,.7),5*np.sin(i*.67+phase)+rng.normal(0,1)] for i in range(n)])
    C=np.stack([tr.rotation(*p) for p in poses]);nz=lambda k:white(rng,k,801)
    alb8=(1+.13*nz(24)+.15*nz(120)+.13*nz(630)+.08*nz(801)).clip(.4,1.7).astype('f');far_alb=(1+.13*rng.normal(size=z.shape)).astype('f').clip(.4,1.7)
    w=2*FN-1;alb1=np.ones((w,w),'f')
    for L in (.64,.32,.16,.08,.04):alb1+=.06*white(rng,int(w*FS/L*2),w)
    alb1=alb1.clip(.4,1.7)
    nu=np.random.default_rng(890100+100*m+j);eye,rho,side=motion(nu,poses[:,0]);fscale=1+nu.normal(0,.01);pp=nu.normal(0,4,2)
    eyes=[np.tile([0,0,datum+1.6],(n,1)),np.c_[eye[:,:2],[height3(z,local,fine,np.array([[a]]),np.array([[b]])).item() for a,b in eye[:,:2]]+eye[:,2]]]
    # A standing observer levels out pebbles under foot
    eyes[1][:,2]=datum+eye[:,2]+np.convolve(np.r_[[eyes[1][0,2]-datum-eye[0,2]]*2,eyes[1][:,2]-datum-eye[:,2],[eyes[1][-1,2]-datum-eye[-1,2]]*2],np.ones(5)/5,'valid')
    us=np.arange(512)-255.5
    def rayset(f,cx,cy):xx,yy=np.meshgrid((us-cx)/f,(-us-cy)/f);return np.stack([xx,yy,np.ones_like(xx)],-1).astype('f')
    sets=[rayset(tr.F,0,0),rayset(tr.F*fscale,*pp)];view=[[],[]]
    for i,R in enumerate(C):
        for k in (0,1):
            a,b,c=np.moveaxis(sets[k]@R.astype('f').T,2,0);phi=np.arctan2(a,c);th=np.rad2deg(np.arctan2(b,np.hypot(a,c)));T=table(z,local,fine,eyes[k][i],poses[i,0])
            q=np.rint(((np.rad2deg(phi)-poses[i,0]+38+180)%360-180)/AZ).astype(int).clip(0,T.shape[0]-1);e=((th+66)/EL).clip(0,T.shape[1]-1.001);g=e.astype(int);f=e-g
            u,v=T[q,g],T[q,g+1];near=np.where(f<.5,u,v);smooth=(u>0)&(v>0)&(np.maximum(u,v)<1.3*np.minimum(u,v))
            d=np.where(smooth,1/((1-f)/np.maximum(u,1e-3)+f/np.maximum(v,1e-3)),near)
            view[k].append((d,(d*np.sin(phi)+eyes[k][i,0]).astype('f'),(d*np.cos(phi)+eyes[k][i,1]).astype('f')))
    g=400+np.arange(-FN+1,FN)*FS/.08;alb1*=tr.remap(alb8,*np.meshgrid(g,g))
    for l,light in enumerate(sun):
        light=light.copy()
        if j%2:light[0]=360-light[0]
        shade8=lighting(local,.08,z,light)*alb8;shadef=lighting(z,80,z,light)*far_alb;shade1=light_fine(z,local,fine,light)*alb1
        random=np.random.default_rng(129301+m*100+j);E=[[],[]];F=[[],[]];dig=[hashlib.sha256(),hashlib.sha256()]
        for i in range(n):
            gamma=random.uniform(.85,1.15);N=random.normal(0,2.1,(512,512)).astype('f')
            for k in (0,1):
                d,X,Y=view[k][i];q=np.maximum(abs(X),abs(Y))
                v=np.where(q<6.35,tr.remap(shade1,FN-1+X/FS,FN-1-Y/FS),np.where(q<31.9,tr.remap(shade8,400+X/.08,400-Y/.08),tr.remap(shadef,405+X/80,405-Y/80)))
                im=np.where(d>0,255*np.clip(v/255,0,1)**gamma,0);im=np.clip(cv2.GaussianBlur(im.astype('f'),(5,5),1.)+N,0,255).astype('uint8');dig[k].update(im.tobytes())
                if PREVIEW and i in (0,1):cv2.imwrite(str(OUT/f'im{m}_{j}_{l}_{k}_{i}.png'),im)
                e,f=observe(im,i%4==0)
                if e is not None:E[k].append(e)
                F[k].append(f)
        P=[pairs(f) for f in F]
        np.savez_compressed(OUT/f'obs{m}_{j}_{l}.npz',C=C,edge=E,L0=P[0][0],L1=P[1][0],sun=light,eye=eyes[1],height0=1.6,rho=rho,side=side,datum=datum,fscale=fscale,pp=pp,digest=[h.hexdigest() for h in dig],site=tr.positions[j],shift=[dx,dy])
        np.savez_compressed(OUT/f'match{m}_{j}_{l}.npz',M0=P[0][1],M1=P[1][1])
    return ref
def main():
    global OUT,PREVIEW
    OUT=Path(sys.argv[1]).resolve();OUT.mkdir(exist_ok=True);PREVIEW=bool(os.environ.get('PREVIEW'))
    for name in sys.argv[2:]:
        setup(name)
        with Pool(8) as pool:bank=np.stack(pool.map(station,range(8)))
        np.savez_compressed(OUT/f'bank{m}.npz',bank=bank)
        edges=np.stack([np.load(OUT/f'obs{m}_{j}_{l}.npz')['edge'] for j in range(8) for l in range(len(sun))]).reshape(8,len(sun),2,6,96,2)
        A=edges.reshape(-1,96,2);vis=A[:,:,1].mean(1);P=np.zeros((len(A),8,3,4),'f');ok=np.where(vis>=.1)[0]
        for start in range(0,len(ok),80):
            ids=ok[start:start+80];r=scene.d.run(bank[:,:,None],A[ids],tr.F);score=r[...,0].copy()
            for k in range(3):
                top=score.argmax(2);t=np.take_along_axis(r,top[:,:,None,None],axis=2)[:,:,0];P[ids,:,k]=np.stack([t[...,0],top*.5,t[...,1],t[...,2]],2)
                np.put_along_axis(score,(top[:,:,None]+np.arange(-14,15))%720,-np.inf,axis=2)
        np.savez_compressed(OUT/f'pose{m}.npz',P=P.reshape(*edges.shape[:3],6,8,3,4),vis=vis.reshape(*edges.shape[:3],6))
        print(m,'done',len(ok),'usable of',len(A),flush=True)
if __name__=='__main__':main()
