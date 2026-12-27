"""Photographs at the Artemis candidate regions near the south pole of the Moon. Run from the original dense/ tools.
   SUNDIR=... FLAT=... CAMERA_OFFSET=... TERR=... python polar.py sweeps OUTDIR BLOCK...     panoramas, one obs{block}_{site}.npz each
   ... python polar.py views OUTDIR BLOCK...                                             single photographs for training the Sun network
Ground: the 5 m shape-from-shading model of the region, craters and rocks below its resolution near the camera, the 20 m LOLA model to 33 km and the 240 m model to 190 km.
Light: the Sun of a random hour, cast shadows out to 190 km, a finite solar disk, light scattered into shadows, and glare only where the Sun reaches the lens."""
import sys,os
from pathlib import Path
POLE=Path(__file__).resolve().parent;_A=sys.argv[1:];SD=Path(os.environ.get('SUNDIR',POLE.parent/'sun_heading')).resolve();sys.argv=sys.argv[:1]
__file__=str(SD/'photo.py');exec(compile((SD/'photo.py').read_text().split("\nif __name__=='__main__':")[0],'photo','exec'))
TERR=Path(os.environ.get('TERR',POLE/'terr')).resolve();BLOCKS=json.loads((POLE/'blocks.json').read_text())
mare.N,mare.ST=3200,5.;REACH=190000.;Rm=1737400.
RR=np.r_[np.arange(.45,6.6,.012),np.arange(6.6,32,.05),np.arange(32,256,.5),np.arange(256,1500,2.),np.arange(1500,8000,8.),np.arange(8000,33000,64.),np.arange(33000,REACH,300.)]
def heights(d):return np.cumsum(np.cumsum(d,1,dtype='i4'),0,dtype='i4')
def terrain(b,rng):
    """Truth of a block in meters around its center, north of the grid up."""
    global Z,FAR,WIDE,CEN,BASE
    d=np.load(TERR/f"polar{b['region']}.npz");Z=(heights(d['truth'])*.005).astype('f');FAR=(heights(np.load(TERR/f"far{b['region']}.npz")['far'])*.25).astype('f');CEN=np.array(d['center']);BASE=float(d['base']);w=np.load(TERR/'wide.npz')['z'];c=(len(w)-1)/2;i=np.arange(-834,835);col=np.rint(c+CEN[0]/240).astype(int);row=np.rint(c-CEN[1]/240).astype(int);WIDE=(w[row+i[0]:row+i[-1]+1,col+i[0]:col+i[-1]+1]*.5-BASE).astype('f');global WOFF;WOFF=np.array([(col-c)*240-CEN[0],(c-row)*240-CEN[1]])
def height(x,y):
    x=np.asarray(x,'f');y=np.asarray(y,'f');sh=x.shape;x=np.atleast_2d(x);y=np.atleast_2d(y);q=np.maximum(abs(x),abs(y));X=x+SX;Y=y+SY;r=np.maximum(abs(X),abs(Y));c=(mare.N-1)/2
    out=tr.remap(Z,c+X/5.,c-Y/5.).astype('f');far=r>7990
    if far.any():out[far]=pick(FAR,(1649.5+X/20)[far],(1649.5-Y/20)[far])
    wide=r>32900
    if wide.any():out[wide]=pick(WIDE,(834+(X-WOFF[0])/240)[wide],(834-(Y-WOFF[1])/240)[wide])
    near=q<255.9
    if MID is not None and near.any():out[near]=pick(MID,(512+x/.5)[near],(512-y/.5)[near])
    return out.reshape(sh)
def sample(h,st,x,y):return height(x,y) if st==80 else _sample(h,st,x,y)
def middle(rng):
    """0.5 m cells around the site with craters up to 15 m and rocks that the 5 m model cannot hold."""
    global MID
    MID=None;v=(np.arange(1025)-512)*.5;x,y=np.meshgrid(v,-v);c=(mare.N-1)/2;b=cv2.remap(Z,(c+(x+SX)/5.).astype('f'),(c-(y+SY)/5.).astype('f'),cv2.INTER_CUBIC);m=b.copy()
    mare.craters(m,.5,rng,float(.02*3**rng.random()),1.5,15.,60.,clear=(0,0,30));features(m,.5,rng,10**rng.uniform(-3.6,-2.6),0.,.5,3.,33);m+=(.055*white(rng,257,1025)+.019*white(rng,1025,1025))*np.clip((np.hypot(x,y)-26)/5,0,1).astype('f');t=np.clip((255-np.maximum(abs(x),abs(y)))/15,0,1).astype('f');MID=(b+(m-b)*t).astype('f')
def flat(f,x,y):n=len(x);k=-(-n//1024)*1024;return f(np.pad(x,(0,k-n),mode='edge').reshape(-1,1024),np.pad(y,(0,k-n),mode='edge').reshape(-1,1024)).ravel()[:n]
def horizon(h,st,light,own=None):
    """Tangent of the terrain horizon toward the Sun for every cell of a grid around the site, relative to the horizontal plane of the site. Near ground at full resolution, the rest on every s-th cell."""
    az=np.deg2rad(light[0]);a,b=float(np.sin(az)),float(np.cos(az));n=len(h);c=(n-1)/2;v=((np.arange(n)-c)*st).astype('f');x,y=np.meshgrid(v,-v);p=(x*a+y*b)/np.float32(Rm);hor=np.full_like(h,-1.);edge=c*st-st
    for d in np.geomspace(st,64*st,40):
        g=cv2.warpAffine(h,np.array([[1,0,a*d/st],[0,1,-b*d/st]]),(n,n),flags=cv2.INTER_LINEAR|cv2.WARP_INVERSE_MAP,borderMode=cv2.BORDER_CONSTANT,borderValue=-1e6);g-=h;g*=np.float32(1/d);g-=p;g-=np.float32(d/2/Rm);np.maximum(hor,g,out=hor)
    s=max(1,(n-1)//200);k=np.arange(0,n,s);xs,ys=x[np.ix_(k,k)],y[np.ix_(k,k)];hs=h[np.ix_(k,k)];ps=p[np.ix_(k,k)];far=np.full_like(hs,-1.)
    for d in np.geomspace(st*2,REACH,max(2,int(np.log(REACH/st/2)/np.log(1.06)))):
        X=xs+np.float32(a*d);Y=ys+np.float32(b*d);w=(np.maximum(abs(X),abs(Y))>edge)|(d>60*st)
        if w.any():g=(flat(own,X[w],Y[w])-hs[w])/np.float32(d)-ps[w]-np.float32(d/2/Rm);far[w]=np.maximum(far[w],g)
    q=(np.arange(n)/s).astype('f');return np.maximum(hor,cv2.remap(far,*np.meshgrid(q,q),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE))
def sunshare(hor,el):t=np.clip((np.deg2rad(el)-np.arctan(hor))/np.deg2rad(.266),-1,1);return (.5+(np.arcsin(t)+t*np.sqrt(np.maximum(0.,1-t*t)))/np.pi).astype('f')
def surface(h,st,light,own):
    """East and north components of the normal (up = 1) with the curvature of the Moon, and the visible share of the Sun."""
    n=len(h);c=(n-1)/2;v=((np.arange(n)-c)*st).astype('f');x,y=np.meshgrid(v,-v);dy,dx=np.gradient(h,st);return (-dx+x/Rm).astype('f'),(dy+y/Rm).astype('f'),sunshare(horizon(h,st,light,own),light[1])
def setup(rng,light):
    """Ground and light of the current site SX, SY: a list of nested levels (nx, ny, share of the Sun, albedo, cell, reach, roughness)."""
    middle(rng);local,fine=ground(None,rng);datum=float(local[400,400]);out=[];nl=lambda X,Y:np.where(np.maximum(abs(X),abs(Y))<31.9,tr.remap(local,400+X/.08,400-Y/.08),height(X,Y))
    w=2*FN-1;alb=np.ones((w,w),'f')
    for L in (.64,.32,.16,.08,.04):alb+=.06*white(rng,int(w*FS/L*2),w)
    out.append((*surface(fine,FS,light,nl),alb.clip(.4,1.7),FS,6.35,.03));out.append((*surface(local,.08,light,height),albedo(rng,801,[(24,.13),(120,.15),(630,.13),(801,.08)]),.08,31.9,.05));out.append((*surface(MID,.5,light,height),albedo(rng,1025,[(20,.1),(200,.08),(1025,.1)]),.5,255.,.08))
    for m,st in ((1601,4.),(1601,20.),(1601,120.),(801,480.)):v=(np.arange(m)-(m-1)/2)*st;x,y=np.meshgrid(v,-v);out.append((*surface(height(x,y),st,light,height),albedo(rng,m,[(12,.08),(m,.06)]),st,(m-1)/2*st-st,.1))
    return local,fine,datum,out
def reach(eye,light):
    """Share of the solar disk seen from an eye."""
    az=np.deg2rad(light[0]);d=np.r_[np.geomspace(1.,300,60),np.geomspace(305,REACH,260)];h=height((eye[0]+np.sin(az)*d)[None],(eye[1]+np.cos(az)*d)[None])[0];return float(sunshare(np.max((h-eye[2])/d-d/2/Rm),light[1]))
def radiance(Q,eye,yaw,fs,pp,local,fine,datum,lev,look,objects,feet,seen):
    """Radiance of one 512 pixel photograph, 1 for a bright sunlit slope. Returns the image and the mask of ground."""
    xx,yy=np.meshgrid((_us-pp[0])/(FOC*fs),(-_us-pp[1])/(FOC*fs));cam=np.stack([xx,yy,np.ones_like(xx)],-1).astype('f');cam/=np.linalg.norm(cam,axis=-1,keepdims=True);ray=cam@Q.astype('f').T;a,b,c=np.moveaxis(ray,2,0);phi=np.arctan2(a,c);th=np.rad2deg(np.arctan2(b,np.hypot(a,c)))
    T=table(None,local,fine,eye,yaw);q=np.rint(((np.rad2deg(phi)-yaw+38+180)%360-180)/AZ).astype(int).clip(0,T.shape[0]-1);e=((th+66)/EL).clip(0,T.shape[1]-1.001);k=e.astype(int);f=e-k
    u,v=T[q,k],T[q,k+1];smooth=(u>0)&(v>0)&(np.maximum(u,v)<1.3*np.minimum(u,v));d=np.where(smooth,1/((1-f)/np.maximum(u,1e-3)+f/np.maximum(v,1e-3)),np.where(f<.5,u,v));X=(d*np.sin(phi)+eye[0]).astype('f');Y=(d*np.cos(phi)+eye[1]).astype('f');r=np.maximum(abs(X),abs(Y));near=d>0;val=np.zeros_like(X);S=look.S;ci_=None
    done=~near
    for nx,ny,vis,alb,st,edge,rough in lev:
        o=(r<edge)&~done
        if not o.any():continue
        c0=(len(nx)-1)/2;U,V=(c0+X/st),(c0-Y/st);g=[tr.remap(z,U,V)[o] for z in (nx,ny,vis,alb)];w=1/np.sqrt(1+g[0]**2+g[1]**2);ci=(g[0]*S[0]+g[1]*S[2]+S[1])*w;ce=-(g[0]*a[o]+g[1]*c[o]+b[o])*w
        z=ci/rough;ci=rough*(np.exp(-.5*z*z)*.3989+z*(.5*(1+np.tanh(.8*z+.09*z**3))));ci=np.maximum(ci,0);ce=np.maximum(ce,.02);val[o]=g[3]*(2*g[2]*ci/(ci+ce)+look.amb);done=done|o
    if look.man and seen>0:
        w=cast(X,Y,feet,look.body,look,.012)
        if w is not None:val=val*(look.dark*.1+(1-look.dark*.1)*w)
    for bb,rr,p,g,pr in objects:
        t=np.deg2rad(bb);w=cast(X,Y,(rr*np.sin(t),rr*np.cos(t)),pr,look,.015)
        if w is not None:val=val*(look.dark*.1+(1-look.dark*.1)*w)
    val=val*look.phase(ray)**look.mix
    for bb,rr,p,g,pr in objects:
        b0=np.deg2rad(bb);ctr=np.array([rr*np.sin(b0),rr*np.cos(b0)]);ax=np.array([np.cos(b0),-np.sin(b0)]);foot=float(height(np.array([[ctr[0]]]),np.array([[ctr[1]]]))[0,0]);W=np.c_[ctr[0]+p[:,0]*ax[0]-eye[0],foot+p[:,1]-eye[2],ctr[1]+p[:,0]*ax[1]-eye[1]]@Q
        if (W[:,2]<.5).any():continue
        fo=FOC*fs;uv=np.c_[W[:,0]/W[:,2]*fo+255.5+pp[0],-W[:,1]/W[:,2]*fo+255.5-pp[1]]
        if uv[:,0].max()<0 or uv[:,0].min()>511:continue
        m=np.zeros((512,512),'uint8');cv2.fillPoly(m,[np.rint(uv*16).astype('i4')],255,cv2.LINE_AA,4);m=m.astype('f')/255;s=np.deg2rad(look.az-bb);front=.5-.5*np.cos(s);side=np.clip((xx-uv[:,0].mean()/fo+255.5/fo)*fo/max(4.,np.ptp(uv[:,0]))*2,-1,1);lam=np.clip(front+.5*np.sin(s)*side,0,1.2)*seen;val=val*(1-m)+g/200.*(look.amb+lam)*m;near=near|(m>.5)
    cs=S@Q;x0=np.rad2deg(np.arccos(np.clip(cam@cs,-1,1)));off=np.rad2deg(np.arccos(np.clip(cs[2],-1,1)));sat=np.zeros_like(near)
    if seen>0 and off<75:
        if look.veil>0:
            hit=look.veil*seen*(.35 if off>33 else 1.);val=val+hit*(3/(x0+3))**look.p+hit*.12*np.clip((75-off)/75,0,1)
            if look.ghost and off<40 and cs[2]>.3:
                sx,sy=cs[0]/cs[2]*FOC,-cs[1]/cs[2]*FOC
                for t in look.gh:val=val+np.float32(t[2]*look.veil*seen*(.45 if t[1]<6 else .15))*(np.hypot(_us[None]+t[0]*sx,_us[:,None]+t[0]*sy)<t[1])
        sat=(x0<.27)&(d<=0)|(x0<seen*(.3+2.5*min(look.veil,1.)))&(off<40)
    return val.astype('f'),near,sat
def develop(rng,V,N,S,look):
    """Exposure and film. One exposure for the sweep, or one for every photograph within a limited range."""
    q=[np.percentile(v[(n)&(yy_<.2)],look.meter) if ((n)&(yy_<.2)).sum()>500 else 0 for v,n in zip(V,N)];top=max(max(q),look.amb*.3,1e-4);G=np.maximum(q,top/2**look.stops) if look.auto else np.full(len(V),np.median([x for x in q if x>top/8] or [top]));out=[]
    for v,s,g in zip(V,S,G):
        e=v/g*look.level/170.;e=255*(1-np.exp(-e)) if look.film else 170*np.minimum(e,1.5);e[s]=255;e=e*(1-look.vig*(np.hypot(_us[None],_us[:,None])/361)**2);im=255*np.clip(e/255,0,1)**look.gamma;im=cv2.GaussianBlur(im.astype('f'),(0,0),look.blur)+rng.normal(0,look.noise,(512,512))+np.sqrt(np.maximum(im,0))*rng.normal(0,look.shot,(512,512));out.append(np.clip(im,0,255).astype('uint8'))
    return out
yy_=np.repeat(((255.5-np.arange(512))/FOC)[:,None],512,1)
def more(rng,look):
    """What a polar photograph needs beyond the film of the mare study."""
    look.amb=10**rng.uniform(-3.3,-2.);look.auto=rng.random()<.6;look.meter=rng.uniform(75,98);look.stops=rng.uniform(1,5);look.film=rng.random()<.5;look.shot=rng.uniform(0,.35);look.gamma=rng.uniform(.5,1.2);look.level=rng.uniform(90,190)
def hour(rng,x,y,want):
    """Sun azimuth on the grid and elevation at a random hour. want: 1 for a site in sunlight, 0 for a site in shadow while the Sun is up."""
    P=CEN+[x,y];rho=np.hypot(*P);lat=-(np.pi/2-2*np.arctan(rho/2/Rm));lon=np.arctan2(*P);z=float(height(np.zeros((1,1)),np.zeros((1,1)))[0,0]);last=None
    for _ in range(3000):
        dec=np.deg2rad(1.54*np.sin(rng.uniform(0,2*np.pi)));H=rng.uniform(-np.pi,np.pi);s=np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(H);el=np.rad2deg(np.arcsin(s))
        if el<.2:continue
        A=np.arctan2(-np.sin(H)*np.cos(dec),np.cos(lat)*np.sin(dec)-np.sin(lat)*np.cos(dec)*np.cos(H));li=np.array([np.rad2deg(A+lon)%360,el]);v=reach(np.array([0,0,z+1.6]),li);last=(li,v) if last is None else last
        if (v>.5)==bool(want):return li,v
    return last
def slope(x,y,b=30.):
    c=(mare.N-1)/2;g=lambda p,q:Z[int(round(c-q/5)),int(round(c+p/5))];return np.rad2deg(np.arctan(np.hypot(g(x+b,y)-g(x-b,y),g(x,y+b)-g(x,y-b))/2/b))
def sites(rng,n=NS,apart=600,reach_=5000,most=15.):
    p=[]
    while len(p)<n:
        q=rng.uniform(-reach_,reach_,2)
        if np.hypot(*q)<reach_ and slope(*q)<=most and all(np.hypot(*(q-o))>apart for o in p):p.append(q)
    return np.array(p)
def sweep(j):
    global SX,SY,MID
    t0=time.time();rng=np.random.default_rng(710000+100*REG+j);SX,SY=S[j];MID=None;li,seen=hour(rng,SX,SY,rng.random()<2/3);local,fine,datum,lev=setup(rng,li);look=Look(rng,li);more(rng,look);dress(rng,look);lander=rng.random()<.4;obj=[(*o,profile(o[2])) for o in outlines(rng,lander,rng.random()<.6,rng.random()<.5)]
    n=int(rng.choice([8,10,12,16,20,24]));full=rng.random()<.7;span=360. if full else rng.uniform(170,330);step=rng.choice([-1,1])*span/(n if full else n-1);step=np.sign(step)*min(abs(step),40.);az0=rng.uniform(0,360);phase=rng.uniform(0,6.28)
    P0=np.array([[az0+i*step+rng.normal(0,.9),-9+4*np.sin(i*.42+phase)+rng.normal(0,.7),5*np.sin(i*.67+phase)+rng.normal(0,1)] for i in range(n)]);C=np.stack([tr.rotation(*p) for p in P0]);eye,rho,side=motion(rng,P0[:,0]);fs=1+rng.normal(0,.01);pp=rng.normal(0,4,2)
    g=np.array([height3(None,local,fine,np.array([[a]]),np.array([[b]])).item() for a,b in eye[:,:2]])-datum;eyes=np.c_[eye[:,:2],datum+eye[:,2]+np.convolve(np.r_[[g[0]]*2,g,[g[-1]]*2],np.ones(5)/5,'valid')];feet=eye[:,:2]-rho*np.c_[np.sin(np.deg2rad(P0[:,0]+side)),np.cos(np.deg2rad(P0[:,0]+side))];see=reach(eyes[0],li)
    R=[radiance(Q,eyes[i],P0[i,0],fs,pp,local,fine,datum,lev,look,obj,feet[i],see) for i,Q in enumerate(C)];I=develop(rng,*zip(*R),look);E=[];F=[]
    for i,im in enumerate(I):cv2.imwrite(str(OUT/f'frames/{REG}_{j}_{i}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,93]);e,f=observe(im,True);E.append(e);F.append(f)
    P=pairs(F);N,s=offset.links(n,*P);q=offset.solve(n,*P);np.savez_compressed(OUT/f'obs{REG}_{j}.npz',C=C,edge=E,L=P[0],N=N,R=s['R'],e=s['e'],g=s['g'],sd=s['sd'],rel=s['rel'],group=s['group'],sun=li,seen=see,eye=eyes,datum=datum,rho=rho,side=side,fs=fs,pp=pp,M=P[1],R_all=q['R'],e_all=q['e'],g_all=q['g'],group_all=q['group'],yaw=P0[:,0],lander=lander,full=full);return j,n,round(time.time()-t0,1),'sun %.1f'%li[1],'lit' if see>.5 else 'shadow','skyline %.2f'%float(np.array(E)[:,:,1].mean()),'groups %d'%len(np.unique(q['group']))
def views(j):
    global SX,SY,MID
    rng=np.random.default_rng(730000+1000*REG+j);SX,SY=S[j];MID=None;li,seen=hour(rng,SX,SY,rng.random()<2/3);local,fine,datum,lev=setup(rng,li);out=[];lab=[]
    for i in range(NV):
        if i%3==0:look=Look(rng,li);more(rng,look);dress(rng,look);obj=[(*o,profile(o[2])) for o in outlines(rng,rng.random()<.5,rng.random()<.7,rng.random()<.5)]
        yaw=rng.uniform(0,360);Q=tr.rotation(yaw,rng.normal(-9,6),rng.normal(0,5));rho=rng.uniform(.2,.9);feet=rng.normal(0,.3,2);e=feet+rho*np.array([np.sin(np.deg2rad(yaw)),np.cos(np.deg2rad(yaw))]);z=height3(None,local,fine,np.array([[e[0]]]),np.array([[e[1]]])).item()+rng.uniform(1.35,1.7);ey=np.array([*e,z]);r=radiance(Q,ey,yaw,1+rng.normal(0,.03),rng.normal(0,6,2),local,fine,datum,lev,look,obj,feet,reach(ey,li));out.append(develop(rng,[r[0]],[r[1]],[r[2]],look)[0]);lab.append([(li[0]-yaw)%360,li[1],yaw,seen])
    return j,np.array(out),np.array(lab)
if __name__=='__main__':
    MODE,OUT=_A[0],Path(_A[1]).resolve();(OUT/'frames').mkdir(parents=True,exist_ok=True);NV=int(os.environ.get('NV','12'));SITES=int(os.environ.get('SITES','48'));PREVIEW=False
    for name in _A[2:]:
        REG=int(name);b=BLOCKS[name];t0=time.time();MID=None;SX=SY=0.;rng=np.random.default_rng(720000+REG);terrain(b,rng);print(REG,'terrain',round(time.time()-t0,1),'s',flush=True)
        if MODE=='sweeps':
            S=sites(rng);np.savez(OUT/f'sites{REG}.npz',sites=S)
            with Pool(int(os.environ.get('P','11'))) as pool:
                for r in pool.imap_unordered(sweep,range(NS)):print('  ',*r,flush=True)
        else:
            S=sites(rng,SITES,apart=100,reach_=7000)
            with Pool(int(os.environ.get('P','20'))) as pool:R=sorted(pool.imap_unordered(views,range(SITES)),key=lambda r:r[0])
            np.savez(OUT/f'views{REG}.npz',image=np.concatenate([r[1] for r in R]),label=np.concatenate([r[2] for r in R]),site=np.repeat([r[0] for r in R],NV))
        print(REG,'done',round(time.time()-t0,1),'s',flush=True)
