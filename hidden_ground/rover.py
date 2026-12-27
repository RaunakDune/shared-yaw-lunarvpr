"""Photographs from a camera 0.7 to 1.2 m above ground whose map misses nearby relief. Run from the original dense/ tools after ground.py.
   python rover.py turn OUTDIR BLOCK...      panoramas from one place, one obs{block}_{station}.npz each
   python rover.py drive OUTDIR BLOCK...     6 to 20 single photographs along a path of 20 to 60 m, every one with its own place, heading and tilt
   python rover.py stand OUTDIR BLOCK...     panoramas from 1.35 to 1.7 m by ../south_pole/polar.py itself, on polar blocks
Light, film and cameras are those of ../south_pole/polar.py. The Sun is 4 to 45 degrees high on mare and rolling ground and that of a random hour on polar ground."""
import sys,os
from pathlib import Path
ROV=Path(__file__).resolve().parent;_B=sys.argv[1:];PD=Path(os.environ.get('POLE',ROV.parent/'south_pole')).resolve();sys.path.insert(0,str(ROV))
import ground as GR
sys.argv=sys.argv[:1]+['x','x'];_src=(PD/'polar.py').read_text();_m=_src.index("\nif __name__=='__main__':");_s=_src[:_m]
def _swap(s,a,b):assert s.count(a)==1,a;return s.replace(a,b)
_s=_swap(_s,"for nx,ny,vis,alb,st,edge,rough in lev:\n        o=(r<edge)&~done","for nx,ny,vis,alb,st,edge,rough,ox,oy in lev:\n        o=(np.maximum(abs(X-ox),abs(Y-oy))<edge)&~done")      # levels of light that do not move with the camera
_s=_swap(_s,"U,V=(c0+X/st),(c0-Y/st)","U,V=(c0+(X-ox)/st).astype('f'),(c0-(Y-oy)/st).astype('f')")
__file__=str(PD/'polar.py');os.environ.setdefault('TERR',str(PD/'terr'));exec(compile(_s,'polar','exec'));_ground=ground;GROUND=GR
MX=MY=0.
def height(x,y):
    """Truth in local meters around the camera place SX, SY: 0.5 m cells around the station MX, MY, then the levels of the block."""
    x=np.asarray(x,'f');y=np.asarray(y,'f');sh=x.shape;x=np.atleast_2d(x);y=np.atleast_2d(y);X=x+SX;Y=y+SY;r=np.maximum(abs(X),abs(Y));out=None
    for z,st,x0,y0,edge in LV:
        n,m=z.shape;k=None if out is None else r>last
        if k is None:out=tr.remap(z,((m-1)/2+(X-x0)/st).astype('f'),((n-1)/2-(Y-y0)/st).astype('f')).astype('f')
        elif k.any():out[k]=pick(z,((m-1)/2+(X-x0)/st)[k].astype('f'),((n-1)/2-(Y-y0)/st)[k].astype('f'))
        else:break
        last=edge
    if MID is not None:
        near=np.maximum(abs(X-MX),abs(Y-MY))<255.9
        if near.any():out[near]=pick(MID,(512+(X-MX)/.5)[near].astype('f'),(512-(Y-MY)/.5)[near].astype('f'))
    return out.reshape(sh)
def flatgrid(n,st):v=(np.arange(n)-(n-1)/2)*st;return np.meshgrid(v,-v)
def far_light(rng,li):
    """Light on the ground around the station, shared by all its photographs."""
    out=[]
    for m,st in ((1601,4.),(1601,20.),(1601,120.) if POLAR else (561,120.),*([(801,480.)] if POLAR else [])):x,y=flatgrid(m,st);out.append([*surface(height(x,y),st,li,height),albedo(rng,m,[(12,.08),(m,.06)]),st,(m-1)/2*st-st,.1])
    return out
def near_light(rng,li):
    """Light on the ground around one camera place, in cells of 1 cm, 8 cm and 0.5 m."""
    local,fine=_ground(None,rng);datum=float(local[400,400]);out=[];nl=lambda X,Y:np.where(np.maximum(abs(X),abs(Y))<31.9,tr.remap(local,(400+X/.08).astype('f'),(400-Y/.08).astype('f')),height(X,Y));w=2*FN-1;alb=np.ones((w,w),'f')
    for L in (.64,.32,.16,.08,.04):alb+=.06*white(rng,int(w*FS/L*2),w)
    out.append((*surface(fine,FS,li,nl),alb.clip(.4,1.7),FS,6.35,.03,0.,0.));out.append((*surface(local,.08,li,height),albedo(rng,801,[(24,.13),(120,.15),(630,.13),(801,.08)]),.08,31.9,.05,0.,0.));x,y=flatgrid(1025,.5);out.append((*surface(height(x,y),.5,li,height),albedo(rng,1025,[(20,.1),(200,.08),(1025,.1)]),.5,255.,.08,0.,0.));return local,fine,datum,out
def start(j,seed,feet=((0,0),)):
    global SX,SY,MX,MY,MID
    rng=np.random.default_rng(seed+100*REG+j);MX,MY=SX,SY=S[j];return rng
def sun(rng):
    if POLAR:return hour(rng,SX,SY,rng.random()<2/3)
    li=light(rng,LAT);return li,reach(np.array([0,0,float(height(np.zeros((1,1)),np.zeros((1,1)))[0,0])+1.]),li)
def turn(j):
    global MID
    t0=time.time();rng=start(j,820000);MID=GR.middle(LV,S[j],rng,PAR);li,seen=sun(rng);H=rng.uniform(.7,1.2);local,fine,datum,lev=near_light(rng,li);lev=lev+[(*f,0.,0.) for f in far_light(rng,li)];look=Look(rng,li);more(rng,look);dress(rng,look);look.man=False;lander=rng.random()<.4;obj=[(*o,profile(o[2])) for o in outlines(rng,lander,False,False)]
    n=int(rng.choice([8,10,12,16,20,24]));full=rng.random()<.7;span=360. if full else rng.uniform(170,330);step=rng.choice([-1,1])*span/(n if full else n-1);step=np.sign(step)*min(abs(step),40.);az0=rng.uniform(0,360);phase=rng.uniform(0,6.28);lean=rng.normal(0,3,2)
    P0=np.array([[az0+i*step+rng.normal(0,.9),-9+lean[0]*np.cos(np.deg2rad(i*step))+rng.normal(0,.7),lean[1]*np.sin(np.deg2rad(i*step))+rng.normal(0,1)] for i in range(n)]);C=np.stack([tr.rotation(*p) for p in P0]);rho=rng.uniform(0,.3);eye=np.c_[rho*np.sin(np.deg2rad(P0[:,0])),rho*np.cos(np.deg2rad(P0[:,0])),np.full(n,H)];fs=1+rng.normal(0,.01);pp=rng.normal(0,4,2);g0=height3(None,local,fine,np.array([[0.]]),np.array([[0.]])).item();eyes=np.c_[eye[:,:2],g0+eye[:,2]];see=reach(eyes[0],li)
    R=[radiance(Q,eyes[i],P0[i,0],fs,pp,local,fine,datum,lev,look,obj,np.zeros(2),see) for i,Q in enumerate(C)];I=develop(rng,*zip(*R),look);E=[];F=[]
    for i,im in enumerate(I):cv2.imwrite(str(OUT/f'frames/{REG}_{j}_{i}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,93]);e,f=observe(im,True);E.append(e);F.append(f)
    P=pairs(F);N,s=offset.links(n,*P);q=offset.solve(n,*P);np.savez_compressed(OUT/f'obs{REG}_{j}.npz',C=C,edge=E,L=P[0],N=N,R=s['R'],e=s['e'],g=s['g'],sd=s['sd'],rel=s['rel'],group=s['group'],sun=li,seen=see,eye=eyes,datum=datum,rho=rho,side=0.,fs=fs,pp=pp,M=P[1],R_all=q['R'],e_all=q['e'],g_all=q['g'],group_all=q['group'],yaw=P0[:,0],lander=lander,full=full,high=H,place=np.zeros((n,2)));return j,n,round(time.time()-t0,1),'sun %.1f'%li[1],'lit' if see>.5 else 'shadow','skyline %.2f'%float(np.array(E)[:,:,1].mean()),'groups %d'%len(np.unique(q['group']))
def drive(j):
    """The nominal camera looks 11 degrees down. The matcher is told no more than that about the tilt of a photograph and nothing about its heading or place."""
    global MID,SX,SY
    t0=time.time();rng=start(j,830000);n=int(rng.integers(6,21));long=rng.uniform(20,60);a=rng.uniform(0,2*np.pi)+np.cumsum(rng.normal(0,.35,40));path=np.cumsum(np.c_[np.sin(a),np.cos(a)],0)*long/40;path-=path.mean(0);t=np.sort(rng.random(n))*39;pl=np.c_[[np.interp(t,np.arange(40),path[:,k]) for k in (0,1)]].T;hd=np.rad2deg(a[t.astype(int)]);MID=GR.middle(LV,S[j],rng,PAR,feet=path);li,_=sun(rng);H=rng.uniform(.7,1.2);far=far_light(rng,li);look=Look(rng,li);more(rng,look);dress(rng,look);look.man=False;fs=1+rng.normal(0,.01);pp=rng.normal(0,4,2);R=[];C=[];yaw=[];see=[];ey=[]
    for i in range(n):
        SX,SY=S[j]+pl[i];local,fine,datum,lev=near_light(rng,li);lev=lev+[(*f,-pl[i,0],-pl[i,1]) for f in far];y=hd[i]+rng.normal(0,30)+(180 if rng.random()<.15 else 0);Q=tr.rotation(y,-11+rng.normal(0,4),rng.normal(0,4));z=height3(None,local,fine,np.array([[0.]]),np.array([[0.]])).item()+H;e=np.array([0.,0.,z]);v=reach(e,li);R.append(radiance(Q,e,y,fs,pp,local,fine,datum,lev,look,[],np.zeros(2),v));C.append(Q);yaw.append(y%360);see.append(v);ey.append(z)
    I=develop(rng,*zip(*R),look);E=[]
    for i,im in enumerate(I):cv2.imwrite(str(OUT/f'frames/{REG}_{j}_{i}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,93]);E.append(observe(im,True)[0])
    R0=np.repeat(tr.rotation(0.,-11.,0.)[None],n,0);np.savez_compressed(OUT/f'obs{REG}_{j}.npz',C=np.array(C),edge=E,R=R0,R_all=R0,group=np.arange(n),group_all=np.arange(n),sun=li,seen=np.mean(see),eye=np.c_[pl,ey],place=pl,fs=fs,pp=pp,yaw=np.array(yaw),high=H);return j,n,round(time.time()-t0,1),'sun %.1f'%li[1],'skyline %.2f'%float(np.array(E)[:,:,1].mean())
if __name__=='__main__' and _B:
    MODE,OUT=_B[0],Path(_B[1]).resolve();(OUT/'frames').mkdir(parents=True,exist_ok=True);PREVIEW=False
    if MODE=='stand':       # polar.py as a program of its own, with the blocks of this study
        import subprocess,tempfile
        with tempfile.TemporaryDirectory() as t:
            t=Path(t);(t/'polar.py').write_text(_src);(t/'blocks.json').write_text(json.dumps({k:v for k,v in GR.BLOCKS.items() if v['kind']=='polar'}));sys.exit(subprocess.run([sys.executable,str(t/'polar.py'),'sweeps',str(OUT),*_B[2:]],env=dict(os.environ,TERR=str(PD/'terr'),SUNDIR=str(SD),FLAT=str(Path(os.environ.get('FLAT',ROV.parent/'flat_sites')).resolve()))).returncode)
    for name in _B[2:]:
        REG=int(name);b=GR.BLOCKS[name];t0=time.time();J=json.loads((GR.TERR/f'block{name}.json').read_text());LV=[(np.array(l[0]),*l[1:]) for l in GR.levels(name,'truth')];S=np.array(J['stations']);PAR=J['par'];POLAR=b['kind']=='polar';MID=None;SX=SY=0.
        if POLAR:CEN=np.array(PAR['center'])
        else:LAT=np.deg2rad(b['center'][1]);RR=RR[RR<33000];REACH=33000.
        np.savez(OUT/f'sites{REG}.npz',sites=S,hollow=J['hollow'])
        with Pool(int(os.environ.get('P','11'))) as pool:
            for r in pool.imap_unordered(dict(turn=turn,drive=drive)[MODE],range(len(S))):print('  ',*r,flush=True)
        print(REG,'done',round(time.time()-t0,1),'s',flush=True)
