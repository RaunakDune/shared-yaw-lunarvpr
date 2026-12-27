"""Simulated photographs whose light depends on where the camera looks, on the mare ground of ../flat_sites. Run from the original dense/ tools.
   CAMERA_OFFSET=... FLAT=... python photo.py sweeps OUTDIR REGION...     panoramas with skylines, links and correspondences, one obs{region}_{site}.npz each
   CAMERA_OFFSET=... FLAT=... python photo.py views OUTDIR REGION...      single photographs in random directions for training the Sun network, one views{region}.npz each
Added to the scenes of flat_sites: brightness by phase angle with an opposition surge, the shadow of the photographer, equipment with lit sides and shadows, and stray light when the Sun is near the field of view.
Every strength is drawn from a wide range of round numbers. No Apollo photograph was used."""
import sys,os
from pathlib import Path
SUN=Path(__file__).resolve().parent;FLAT=Path(os.environ.get('FLAT',SUN.parent/'flat_sites')).resolve();ARGV=sys.argv[1:];sys.argv=sys.argv[:1]
__file__=str(FLAT/'scene.py');exec(compile((FLAT/'scene.py').read_text().split('\ndef station(j):')[0],'flat-scene','exec'))
_us=np.arange(512)-255.5
def unit(az,el):a,e=np.deg2rad([az,el]);return np.array([np.sin(a)*np.cos(e),np.sin(e),np.cos(a)*np.cos(e)],'f')
class Look:
    """One site's light and film, drawn once per site."""
    def __init__(s,rng,light):
        s.az,s.el=light;s.S=unit(*light);s.beta=rng.uniform(.2,1.3);s.B0=rng.uniform(0,1.);s.h=rng.uniform(.02,.09);s.mix=rng.uniform(.5,.9);s.veil=10**rng.uniform(-1.6,.1) if rng.random()<.85 else 0.;s.p=rng.uniform(1.,2.);s.ghost=rng.random()<.6
        s.level=rng.uniform(80,150);s.gamma=rng.uniform(.75,1.25);s.noise=rng.uniform(1,5);s.blur=rng.uniform(.7,1.6);s.vig=rng.uniform(0,.35);s.man=rng.random()<.9;s.tall=rng.uniform(1.7,1.95);s.wide=rng.uniform(.8,1.25);s.dark=rng.uniform(.03,.25)
        s.dxy=np.zeros(2)
    def phase(s,ray):
        g=np.arccos(np.clip(-(ray@s.S),-1,1));return np.exp(-s.beta*g)*(1+s.B0/(1+np.tan(np.minimum(g,3.)/2)/s.h))/(1+s.B0*.12)
def outlines(rng,lander,kit,man):
    """Upright objects: bearing, distance, polygon (across, up) in meters, gray level, roundness."""
    out=[];b=rng.uniform(0,360);d=10+45*rng.random()**1.3;w=rng.uniform(4,9)/2;q=lambda a:a*rng.uniform(.85,1.15)
    if lander:
        out.append((b,d,np.array([[-q(w),1.2],[-q(w),3.1],[-q(w*.55),3.3],[-q(w*.6),5.4],[-q(w*.3),7],[q(w*.3),7],[q(w*.6),5.6],[q(w*.55),3.3],[q(w),3.1],[q(w),1.2]]),rng.uniform(90,235)))
        for s in (-1,1):out.append((b,d,np.array([[s*w*.8,1.4],[s*w*1.3,0],[s*w*1.36,0],[s*w*.92,1.6]]),rng.uniform(80,220)))
    for _ in range(rng.integers(1,6) if kit else 0):
        a,r=(b+rng.normal(0,70))%360,rng.uniform(4,40);k=rng.integers(2)
        if k==0:
            h=rng.uniform(1.2,2.3);out.append((a,r,np.array([[-.02,0],[-.02,h],[.02,h],[.02,0]]),rng.uniform(120,240)))
            if rng.random()<.5:out.append((a,r,np.array([[0,h-.7],[0,h],[1.,h-.02],[1.,h-.7]]),rng.uniform(90,220)))
        else:h,l=rng.uniform(.3,1.2),rng.uniform(.3,1.2);out.append((a,r,np.array([[-l/2,0],[-l/2,h],[l/2,h],[l/2,0]]),rng.uniform(70,235)))
    if man:out.append((rng.uniform(0,360),rng.uniform(3,30),np.array([[-.25,0],[-.42,.9],[-.38,1.5],[-.16,1.85],[.16,1.85],[.38,1.5],[.42,.9],[.25,0]]),rng.uniform(150,245)))
    return sorted(out,key=lambda o:-o[1])
def profile(p,n=64):
    """Left and right edge of a polygon at n heights."""
    z=np.linspace(0,p[:,1].max(),n);L=np.full(n,9e3);H=np.full(n,-9e3);q=np.vstack([p,p[:1]])
    for (x0,y0),(x1,y1) in zip(q[:-1],q[1:]):
        if y0==y1:continue
        t=(z-y0)/(y1-y0);k=(t>=0)&(t<=1);x=x0+t*(x1-x0);L[k]=np.minimum(L[k],x[k]);H[k]=np.maximum(H[k],x[k])
    return z,L,H
BODY=np.array([[-.24,0],[-.27,.75],[-.4,.95],[-.46,1.2],[-.4,1.5],[-.18,1.6],[-.17,1.85],[.17,1.85],[.18,1.6],[.4,1.5],[.46,1.2],[.4,.95],[.27,.75],[.24,0]])
def cast(X,Y,base,prof,look,soft):
    """Share of sunlight that reaches flat ground at X, Y past an upright object at base."""
    a=np.deg2rad(look.az);x=X-base[0];y=Y-base[1];s=-(x*np.sin(a)+y*np.cos(a));t=x*np.cos(a)-y*np.sin(a);z,L,H=prof;h=s*np.tan(np.deg2rad(look.el));k=(h>=0)&(h<=z[-1])
    if not k.any():return None
    q=np.clip(h[k]/z[-1]*(len(z)-1),0,len(z)-1).astype(int);w=.004*np.maximum(s[k],.5)+soft;v=np.ones_like(X);v[k]=1-np.clip((t[k]-L[q])/w+.5,0,1)*np.clip((H[q]-t[k])/w+.5,0,1);return v
def setup(rng,light):
    """Ground and lit textures of the current site SX, SY."""
    middle(rng,PAR);local,fine=ground(None,rng);datum=float(local[400,400]);lit=[(shade(local,.08,light)*albedo(rng,801,[(24,.13),(120,.15),(630,.13),(801,.08)]),.08,31.9),(shade(MID,.5,light)*albedo(rng,1025,[(20,.1),(200,.08),(1025,.1)]),.5,255.)]
    for m,st in ((1601,2.),(1025,16.),(561,120.)):v=(np.arange(m)-(m-1)/2)*st;x,y=np.meshgrid(v,-v);lit.append((shade(height(x,y),st,light)*albedo(rng,m,[(12,.08),(m,.06)]),st,(m-1)/2*st-st))
    w=2*FN-1;alb=np.ones((w,w),'f')
    for L in (.64,.32,.16,.08,.04):alb+=.06*white(rng,int(w*FS/L*2),w)
    lit.insert(0,(light_fine(None,local,fine,light)*alb.clip(.4,1.7),FS,6.35));return local,fine,datum,lit
def expose(rng,Q,eye,yaw,fs,pp,local,fine,datum,lit,look,objects,feet):
    """One 512 pixel photograph."""
    xx,yy=np.meshgrid((_us-pp[0])/(FOC*fs),(-_us-pp[1])/(FOC*fs));cam=np.stack([xx,yy,np.ones_like(xx)],-1).astype('f');cam/=np.linalg.norm(cam,axis=-1,keepdims=True);ray=cam@Q.astype('f').T;a,b,c=np.moveaxis(ray,2,0);phi=np.arctan2(a,c);th=np.rad2deg(np.arctan2(b,np.hypot(a,c)))
    T=table(None,local,fine,eye,yaw);q=np.rint(((np.rad2deg(phi)-yaw+38+180)%360-180)/AZ).astype(int).clip(0,T.shape[0]-1);e=((th+66)/EL).clip(0,T.shape[1]-1.001);k=e.astype(int);f=e-k
    u,v=T[q,k],T[q,k+1];smooth=(u>0)&(v>0)&(np.maximum(u,v)<1.3*np.minimum(u,v));d=np.where(smooth,1/((1-f)/np.maximum(u,1e-3)+f/np.maximum(v,1e-3)),np.where(f<.5,u,v));X=(d*np.sin(phi)+eye[0]).astype('f');Y=(d*np.cos(phi)+eye[1]).astype('f');r=np.maximum(abs(X),abs(Y));val=np.zeros_like(X)
    for h,st,edge in reversed(lit):c0=(len(h)-1)/2;o=r<edge;val=np.where(o,tr.remap(h,c0+X/st,c0-Y/st),val)
    near=d>0
    if look.man:
        w=cast(X,Y,feet,look.body,look,.012)
        if w is not None:val=val*(look.dark+(1-look.dark)*w)
    for bb,rr,p,g,pr in objects:
        t=np.deg2rad(bb);w=cast(X,Y,(rr*np.sin(t),rr*np.cos(t)),pr,look,.015)
        if w is not None:val=val*(look.dark+(1-look.dark)*w)
    val=val*look.phase(ray)**look.mix
    rq=np.array([np.sin(np.deg2rad(yaw)),np.cos(np.deg2rad(yaw))])
    for bb,rr,p,g,pr in objects:
        b0=np.deg2rad(bb);ctr=np.array([rr*np.sin(b0),rr*np.cos(b0)]);ax=np.array([np.cos(b0),-np.sin(b0)]);W=np.c_[ctr[0]+p[:,0]*ax[0]-eye[0],datum+p[:,1]-eye[2],ctr[1]+p[:,0]*ax[1]-eye[1]]@Q
        if (W[:,2]<.5).any():continue
        fo=FOC*fs;uv=np.c_[W[:,0]/W[:,2]*fo+255.5+pp[0],-W[:,1]/W[:,2]*fo+255.5-pp[1]]
        if uv[:,0].max()<0 or uv[:,0].min()>511:continue
        m=np.zeros((512,512),'uint8');cv2.fillPoly(m,[np.rint(uv*16).astype('i4')],255,cv2.LINE_AA,4);m=m.astype('f')/255;s=np.deg2rad(look.az-bb);front=.5-.5*np.cos(s);side=np.clip((xx-uv[:,0].mean()/fo+255.5/fo)*fo/max(4.,np.ptp(uv[:,0]))*2,-1,1);lam=np.clip(front+.5*np.sin(s)*side,0,1.2);G=g*(look.dark+(1-look.dark)*lam)*(1+.12*look.tex);val=val*(1-m)+G*m;near=near|(m>.5)
    k=near&(yy<.25);ref=np.median(val[k]) if k.sum()>500 else 90.;val=val*(look.level/max(ref,2.))**.85;val=np.where(near,255*(1-np.exp(-val/170.)),0)
    cs=look.S@Q;x0=np.rad2deg(np.arccos(np.clip(cam@cs,-1,1)));off=np.rad2deg(np.arccos(np.clip(cs[2],-1,1)))      # stray light around the Sun
    if look.veil>0 and off<75:
        hit=look.veil*255*(.35 if off>33 else 1.);val=val+hit*(3/(x0+3))**look.p+hit*.12*np.clip((75-off)/75,0,1)
        if off<28:val=np.where(x0<.5+2.5*min(look.veil,1.),255,val)
        if look.ghost and off<40 and cs[2]>.3:
            sx,sy=cs[0]/cs[2]*FOC,-cs[1]/cs[2]*FOC
            for t in look.gh:cv2.circle(val,(int(np.clip(255-t[0]*sx,-900,1400)),int(np.clip(255-t[0]*sy,-900,1400))),int(t[1]),float(min(255,val.mean()+t[2]*look.veil*120)),-1,cv2.LINE_AA) if t[1]<6 else val.__iadd__(np.float32(t[2]*look.veil*40)*(np.hypot(_us[None]+t[0]*sx,_us[:,None]+t[0]*sy)<t[1]))
    val=val*(1-look.vig*(np.hypot(_us[None],_us[:,None])/361)**2);im=255*np.clip(val/255,0,1)**look.gamma;im=cv2.GaussianBlur(im.astype('f'),(0,0),look.blur)+rng.normal(0,look.noise,(512,512));return np.clip(im,0,255).astype('uint8')
def dress(rng,look):
    look.body=profile(BODY*[look.wide,look.tall/1.85]);look.tex=cv2.resize(rng.normal(size=(64,64)).astype('f'),(512,512),interpolation=cv2.INTER_NEAREST);look.gh=[(rng.uniform(-.2,1.4),rng.uniform(3,70),rng.uniform(.2,1)) for _ in range(rng.integers(1,5))]
def light(rng,lat):
    """The Sun rises or sets along the arc of a day at this latitude, elevation 4 to 45 degrees, half of them below 15."""
    el=rng.uniform(4,15) if rng.random()<.5 else rng.uniform(15,45);dec=np.deg2rad(rng.uniform(-1.5,1.5));e=np.deg2rad(el);a=np.rad2deg(np.arccos(np.clip((np.sin(dec)-np.sin(lat)*np.sin(e))/(np.cos(lat)*np.cos(e)),-1,1)));return np.array([a if rng.random()<.5 else 360-a,el])
def sweep(j):
    global SX,SY
    t0=time.time();rng=np.random.default_rng(610000+100*REG+j);SX,SY=S[j];li=light(rng,LAT);local,fine,datum,lit=setup(rng,li);look=Look(rng,li);dress(rng,look);lander=rng.random()<.6;obj=[(*o,profile(o[2])) for o in outlines(rng,lander,rng.random()<.8,rng.random()<.6)]
    n=int(rng.choice([8,10,12,16,20,24]));full=rng.random()<.7;span=360. if full else rng.uniform(170,330);step=rng.choice([-1,1])*span/(n if full else n-1);step=np.sign(step)*min(abs(step),40.);az0=rng.uniform(0,360);phase=rng.uniform(0,6.28)
    P0=np.array([[az0+i*step+rng.normal(0,.9),-9+4*np.sin(i*.42+phase)+rng.normal(0,.7),5*np.sin(i*.67+phase)+rng.normal(0,1)] for i in range(n)]);C=np.stack([tr.rotation(*p) for p in P0]);eye,rho,side=motion(rng,P0[:,0]);fs=1+rng.normal(0,.01);pp=rng.normal(0,4,2)
    g=np.array([height3(None,local,fine,np.array([[a]]),np.array([[b]])).item() for a,b in eye[:,:2]])-datum;eyes=np.c_[eye[:,:2],datum+eye[:,2]+np.convolve(np.r_[[g[0]]*2,g,[g[-1]]*2],np.ones(5)/5,'valid')];E=[];F=[];ground_=eye[:,:2]-rho*np.c_[np.sin(np.deg2rad(P0[:,0]+side)),np.cos(np.deg2rad(P0[:,0]+side))]
    for i,Q in enumerate(C):
        im=expose(rng,Q,eyes[i],P0[i,0],fs,pp,local,fine,datum,lit,look,obj,ground_[i]);cv2.imwrite(str(OUT/f'frames/{REG}_{j}_{i}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,93]);e,f=observe(im,True);E.append(e);F.append(f)
    P=pairs(F);N,s=offset.links(n,*P);q=offset.solve(n,*P);np.savez_compressed(OUT/f'obs{REG}_{j}.npz',C=C,edge=E,L=P[0],N=N,R=s['R'],e=s['e'],g=s['g'],sd=s['sd'],rel=s['rel'],group=s['group'],sun=li,eye=eyes,datum=datum,rho=rho,side=side,fs=fs,pp=pp,M=P[1],R_all=q['R'],e_all=q['e'],g_all=q['g'],group_all=q['group'],yaw=P0[:,0],lander=lander,full=full);return j,n,round(time.time()-t0,1),round(float(np.array(E)[:,:,1].mean()),2)
def views(j):
    """NV photographs of one place under one Sun."""
    global SX,SY
    rng=np.random.default_rng(630000+1000*REG+j);SX,SY=rng.uniform(-6000,6000,2);li=light(rng,LAT);local,fine,datum,lit=setup(rng,li);look=Look(rng,li);out=[];lab=[]
    for i in range(NV):
        if i%3==0:look=Look(rng,li);dress(rng,look);obj=[(*o,profile(o[2])) for o in outlines(rng,rng.random()<.5,rng.random()<.7,rng.random()<.5)]
        yaw=rng.uniform(0,360);Q=tr.rotation(yaw,rng.normal(-9,6),rng.normal(0,5));rho=rng.uniform(.2,.9);feet=rng.normal(0,.3,2);e=feet+rho*np.array([np.sin(np.deg2rad(yaw)),np.cos(np.deg2rad(yaw))]);z=height3(None,local,fine,np.array([[e[0]]]),np.array([[e[1]]])).item()+rng.uniform(1.35,1.7)
        out.append(expose(rng,Q,np.array([*e,z]),yaw,1+rng.normal(0,.03),rng.normal(0,6,2),local,fine,datum,lit,look,obj,feet));lab.append([(li[0]-yaw)%360,li[1],yaw])
    return j,np.array(out),np.array(lab)
if __name__=='__main__':
    MODE,OUT=ARGV[0],Path(ARGV[1]).resolve();(OUT/'frames').mkdir(parents=True,exist_ok=True);B=json.loads((SUN/'regions.json').read_text());NV=int(os.environ.get('NV','12'));SITES=int(os.environ.get('SITES','48'));PREVIEW=False
    for name in ARGV[2:]:
        REG=int(name);b=B[name];t0=time.time();Z,M,farf,PAR=mare.region(int(b.get('seed',REG)),*b['center']);base=np.float32(np.median(Z));Z-=base;M-=base;c=np.arange(-300,301)*120.;X,Y=np.meshgrid(c,-c);FAR=(farf(X,Y)-base).astype('f');rng=np.random.default_rng(620000+REG);LAT=np.deg2rad(b['center'][1]);print(REG,'terrain',round(time.time()-t0,1),'s',flush=True)
        if MODE=='sweeps':
            S=sites(rng);np.savez_compressed(OUT/f'region{REG}.npz',map=np.round(M*50).astype('i4' if abs(M).max()>600 else 'i2'),far=FAR,sites=S,**{f'p_{k}':v for k,v in PAR.items()})
            with Pool(int(os.environ.get('P','11'))) as pool:
                for r in pool.imap_unordered(sweep,range(NS)):print('  site, frames, seconds, skyline confidence',r,flush=True)
        else:
            with Pool(int(os.environ.get('P','20'))) as pool:R=sorted(pool.imap_unordered(views,range(SITES)),key=lambda r:r[0])
            np.savez(OUT/f'views{REG}.npz',image=np.concatenate([r[1] for r in R]),label=np.concatenate([r[2] for r in R]),site=np.repeat([r[0] for r in R],NV))
        print(REG,'done',round(time.time()-t0,1),'s',flush=True)
