"""Panoramas on simulated mare ground, seen by a camera held off the turning axis. Run from the original dense/ tools.
   CAMERA_OFFSET=.../camera_offset python scene.py OUTDIR REGION...
Ground levels: 1 cm cells to 6.4 m, 8 cm to 32 m, 0.5 m to 256 m, the 2 m region to its edge and LDEM 128 beyond. The map never enters here except to be saved."""
import sys,os,json,time
from pathlib import Path
STUDY=Path(__file__).resolve().parent;CO=Path(os.environ.get('CAMERA_OFFSET',STUDY.parent/'camera_offset')).resolve();ARGS=sys.argv[1:];sys.argv=sys.argv[:1]
__file__=str(CO/'scene.py');exec(compile((CO/'scene.py').read_text().split('\ndef station(j):')[0],'camera-offset-scene','exec'))
sys.path[:0]=[str(STUDY),str(CO)];import mare,offset
FOC=600.;tr.F=FOC;NS=11;LEVEL={}
RR=np.r_[np.arange(.45,6.6,.012),np.arange(6.6,32,.05),np.arange(32,256,.5),np.arange(256,1500,2.),np.arange(1500,6000,8.),np.arange(6000,32001,64.)]
_sample=sample
def pick(img,u,v):
    n=len(u);k=-(-n//4096)*4096;return tr.remap(img,np.pad(u,(0,k-n)).reshape(-1,4096),np.pad(v,(0,k-n)).reshape(-1,4096)).ravel()[:n]
def height(x,y):
    """Composite ground of the current site in local meters, east and north."""
    x=np.asarray(x,'f');y=np.asarray(y,'f');sh=x.shape;x=np.atleast_2d(x);y=np.atleast_2d(y);q=np.maximum(abs(x),abs(y));X=x+SX;Y=y+SY;c=(mare.N-1)/2
    out=tr.remap(Z,c+X/mare.ST,c-Y/mare.ST).astype('f');far=np.maximum(abs(X),abs(Y))>c*mare.ST-4
    if far.any():out[far]=pick(FAR,(300+X/120)[far],(300-Y/120)[far])
    near=q<255.9
    if MID is not None and near.any():out[near]=pick(MID,(512+x/.5)[near],(512-y/.5)[near])
    return out.reshape(sh)
def sample(h,st,x,y):return height(x,y) if st==80 else _sample(h,st,x,y)
def sites(rng,n=NS,apart=600,reach=5000):
    p=[]
    while len(p)<n:
        q=rng.uniform(-reach,reach,2)
        if np.hypot(*q)<reach and all(np.hypot(*(q-o))>apart for o in p):p.append(q)
    return np.array(p)
def middle(rng,p):
    """0.5 m cells around the site with the craters and rocks that a 2 m grid cannot hold."""
    global MID
    MID=None;v=(np.arange(1025)-512)*.5;x,y=np.meshgrid(v,-v);c=(mare.N-1)/2;b=cv2.remap(Z,(c+(x+SX)/mare.ST).astype('f'),(c-(y+SY)/mare.ST).astype('f'),cv2.INTER_CUBIC);m=b.copy()
    mare.craters(m,.5,rng,p['k'],1.5,6.,p['deq'],clear=(0,0,30));features(m,.5,rng,10**rng.uniform(-3.6,-2.6),0.,.5,3.,33);m+=(.055*white(rng,257,1025)+.019*white(rng,1025,1025))*np.clip((np.hypot(x,y)-26)/5,0,1).astype('f');t=np.clip((255-np.maximum(abs(x),abs(y)))/15,0,1).astype('f');MID=(b+(m-b)*t).astype('f')
def shade(h,st,light):
    az,el=np.deg2rad(light);a,b=np.sin(az),np.cos(az);n=len(h);c=(n-1)/2;v=(np.arange(n)-c)*st;x,y=np.meshgrid(v,-v);x=x.astype('f');y=y.astype('f');dy,dx=np.gradient(h,st);nx=-dx;ny=dy;inc=((nx*a+ny*b)*np.cos(el)+np.sin(el))/np.sqrt(1+nx*nx+ny*ny);hor=np.full_like(h,-1.)
    for d in np.geomspace(st,min(12000,700/np.tan(el)),36):
        X=x+a*d;Y=y+b*d;w=np.maximum(abs(X),abs(Y))<c*st;H=np.where(w,tr.remap(h,c+X/st,c-Y/st),0);H=np.where(w,H,height(X,Y)) if (~w).any() else H;np.maximum(hor,(H-h)/d-d/2/tr.R,out=hor)
    t=np.clip((el-np.arctan(hor))/np.deg2rad(.266),-1,1);vis=.5+(np.arcsin(t)+t*np.sqrt(np.maximum(0.,1-t*t)))/np.pi;return (4+246*np.maximum(0,inc)**.61*(.04+.96*vis)).astype('f')
def albedo(rng,n,cells):
    a=np.ones((n,n),'f')
    for k,s in cells:a+=s*white(rng,k,n)
    return a.clip(.4,1.7)
def station(j):
    global SX,SY
    t0=time.time();rng=np.random.default_rng(560000+100*REG+j);SX,SY=S[j];middle(rng,PAR);local,fine=ground(None,rng);datum=float(local[400,400]);n=int(rng.choice([12,16,20,24]));light=np.array(SUN[j])
    az0=rng.uniform(0,360);step=rng.choice([-1,1])*360/n;phase=rng.uniform(0,6.28);poses=np.array([[az0+i*step+rng.normal(0,.9),-9+4*np.sin(i*.42+phase)+rng.normal(0,.7),5*np.sin(i*.67+phase)+rng.normal(0,1)] for i in range(n)]);C=np.stack([tr.rotation(*p) for p in poses])
    eye,rho,side=motion(rng,poses[:,0]);fs=1+rng.normal(0,.01);pp=rng.normal(0,4,2);g=np.array([height3(None,local,fine,np.array([[a]]),np.array([[b]])).item() for a,b in eye[:,:2]])-datum;eyes=np.c_[eye[:,:2],datum+eye[:,2]+np.convolve(np.r_[[g[0]]*2,g,[g[-1]]*2],np.ones(5)/5,'valid')]
    lit=[(shade(local,.08,light)*albedo(rng,801,[(24,.13),(120,.15),(630,.13),(801,.08)]),.08,31.9),(shade(MID,.5,light)*albedo(rng,1025,[(20,.1),(200,.08),(1025,.1)]),.5,255.)]
    for m,st in ((1601,2.),(1025,16.),(561,120.)):v=(np.arange(m)-(m-1)/2)*st;x,y=np.meshgrid(v,-v);lit.append((shade(height(x,y),st,light)*albedo(rng,m,[(12,.08),(m,.06)]),st,(m-1)/2*st-st))
    w=2*FN-1;alb=np.ones((w,w),'f')
    for L in (.64,.32,.16,.08,.04):alb+=.06*white(rng,int(w*FS/L*2),w)
    lit.insert(0,(light_fine(None,local,fine,light)*alb.clip(.4,1.7),FS,6.35));us=np.arange(512)-255.5;xx,yy=np.meshgrid((us-pp[0])/(FOC*fs),(-us-pp[1])/(FOC*fs));rays=np.stack([xx,yy,np.ones_like(xx)],-1).astype('f');E=[];F=[]
    for i,Q in enumerate(C):
        a,b,c=np.moveaxis(rays@Q.astype('f').T,2,0);phi=np.arctan2(a,c);th=np.rad2deg(np.arctan2(b,np.hypot(a,c)));T=table(None,local,fine,eyes[i],poses[i,0]);q=np.rint(((np.rad2deg(phi)-poses[i,0]+38+180)%360-180)/AZ).astype(int).clip(0,T.shape[0]-1);e=((th+66)/EL).clip(0,T.shape[1]-1.001);k=e.astype(int);f=e-k
        u,v=T[q,k],T[q,k+1];smooth=(u>0)&(v>0)&(np.maximum(u,v)<1.3*np.minimum(u,v));d=np.where(smooth,1/((1-f)/np.maximum(u,1e-3)+f/np.maximum(v,1e-3)),np.where(f<.5,u,v));X=(d*np.sin(phi)+eyes[i,0]).astype('f');Y=(d*np.cos(phi)+eyes[i,1]).astype('f');r=np.maximum(abs(X),abs(Y));val=np.zeros_like(X)
        for h,st,edge in reversed(lit):c0=(len(h)-1)/2;o=r<edge;val=np.where(o,tr.remap(h,c0+X/st,c0-Y/st),val)
        im=np.where(d>0,255*np.clip(val/255,0,1)**rng.uniform(.85,1.15),0);im=np.clip(cv2.GaussianBlur(im.astype('f'),(5,5),1.)+rng.normal(0,2.1,(512,512)),0,255).astype('uint8')
        if PREVIEW and i<3:cv2.imwrite(str(OUT/f'im{REG}_{j}_{i}.png'),im)
        if SAVE:cv2.imwrite(str(OUT/f'frames/{REG}_{j}_{i}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,93])
        e,f=observe(im,True);E.append(e);F.append(f)
    P=pairs(F);N,s=offset.links(n,*P);q=offset.solve(n,*P);np.savez_compressed(OUT/f'obs{REG}_{j}.npz',C=C,edge=E,L=P[0],N=N,R=s['R'],e=s['e'],g=s['g'],sd=s['sd'],rel=s['rel'],group=s['group'],sun=light,eye=eyes,datum=datum,rho=rho,side=side,fs=fs,pp=pp,M=P[1],R_all=q['R'],e_all=q['e'],g_all=q['g'],group_all=q['group']);return j,n,round(time.time()-t0,1),round(float(np.array(E)[:,:,1].mean()),2)
if __name__=='__main__':
    OUT=Path(ARGS[0]).resolve();(OUT/'frames').mkdir(parents=True,exist_ok=True);PREVIEW=bool(os.environ.get('PREVIEW'));SAVE=not os.environ.get('NOFRAMES');B=json.loads((STUDY/'regions.json').read_text())
    for name in ARGS[1:]:
        REG=int(name);b=B[name];t0=time.time();Z,M,farf,PAR=mare.region(REG,*b['center']);base=np.float32(np.median(Z));Z-=base;M-=base;c=np.arange(-300,301)*120.;X,Y=np.meshgrid(c,-c);FAR=(farf(X,Y)-base).astype('f');rng=np.random.default_rng(570000+REG);S=sites(rng);lat=np.deg2rad(b['center'][1]);SUN=[]
        for j in range(NS):el=[rng.uniform(7,15),rng.uniform(15,35)][j%2];cz=np.clip((0-np.sin(lat)*np.sin(np.deg2rad(el)))/(np.cos(lat)*np.cos(np.deg2rad(el))),-1,1);a=np.rad2deg(np.arccos(cz));SUN.append([a if rng.random()<.5 else 360-a,el])
        if not os.environ.get('NOMAP'):np.savez_compressed(OUT/f'region{REG}.npz',map=np.round(M*50).astype('i4' if abs(M).max()>600 else 'i2'),far=FAR,sites=S,sun=SUN,**{f'p_{k}':v for k,v in PAR.items()})
        print(REG,'terrain',round(time.time()-t0,1),'s',{k:round(v,3) for k,v in PAR.items()},flush=True)
        with Pool(int(os.environ.get('P','11'))) as pool:
            for r in pool.imap_unordered(station,range(NS)):print('  site, frames, seconds, skyline confidence',r,flush=True)
        print(REG,'done',round(time.time()-t0,1),'s',flush=True)
