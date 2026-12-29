"""Small pieces of lunar ground under a low Sun, rendered on a GPU at 4 mm: soil, craters and rocks, photographed from about eye height without equipment.
Two nested height fields of 2048 cells follow the camera target (8.2 m in cells of 4 mm, 115 m in cells of 56 mm). Shadows are exact for parallel light (running maximum toward the Sun) with the width of the solar disk. Reflection as in ../south_pole/polar.py.
rocks='facets'  convex blocks cut by random planes, more or less rounded, rough, half buried, with a brightness of their own
rocks='mounds'  the half ellipsoids of the earlier training ground, as smooth as they were there (cells of 8 cm above 16 cm)
rocks='none'"""
import os,math,numpy as np,torch,torch.nn.functional as F
dev=os.environ.get('DEV','cuda');N=int(os.environ.get('NI','2048'));NO=int(os.environ.get('NO','2048'));CI,CO=.004,.056;FAST=NO<2048
def white(g,m,n):
    m=max(4,int(m));x=torch.randn(1,1,m,m,device=dev,generator=g);return F.interpolate(x,(n,n),mode='bicubic',align_corners=True)[0,0] if m<n else F.interpolate(x,(n,n),mode='area')[0,0]
_f={}
def field(g,c,bands,n=N):
    """Isotropic noise: a sum of bands (wavelength, standard deviation), each one octave wide."""
    if c not in _f:k=torch.fft.fftfreq(n,c,device=dev)[:,None]**2+torch.fft.rfftfreq(n,c,device=dev)[None]**2;_f[c]=torch.log2(k.sqrt().clamp(min=1e-6))
    q=_f[c];S=torch.zeros_like(q)
    for L,a in bands:b=torch.exp(-.5*((q+math.log2(L))/.42)**2);S=S+a*a*b/(b.sum()*2)
    x=torch.randn(n,n,device=dev,generator=g);return torch.fft.irfft2(torch.fft.rfft2(x)*S.sqrt(),s=(n,n))*n
def grid(n,c):v=(torch.arange(n,device=dev)-(n-1)/2)*c;return v[None].expand(n,n),-v[:,None].expand(n,n)          # east, north; row 0 is north
def at(H,c,x,y,mode='bilinear'):
    """Values of a field with cell c at x, y."""
    s=2/((H.shape[-1]-1)*c);q=torch.stack([x*s,-y*s],-1).reshape(1,1,-1,2);return F.grid_sample(H[None,None],q,mode=mode,padding_mode='border',align_corners=True)[0,0,0].reshape(x.shape)
class Style:
    """What the places of one group have in common: roughness, how many rocks, what they are made of."""
    def __init__(s,rng,rocks='facets',**k):
        s.rocks=rocks;s.slope=rng.uniform(1.,3.8);s.fall=rng.uniform(.0,.5);s.density=10**rng.uniform(-1.1,.4);s.lo,s.hi=.05,rng.uniform(.2,.7);s.power=rng.uniform(1.,2.4);s.bright=rng.uniform(.85,1.7);s.spread=rng.uniform(0,.2);s.round=rng.uniform(.004,.05);s.rough=rng.uniform(.008,.04);s.craters=rng.uniform(0,.12);s.soil=rng.uniform(.03,.13);s.dust=rng.uniform(0,.8)
        s.__dict__.update(k)
class Place:
    def __init__(s,seed,st):
        rng=np.random.default_rng([77,seed]);g=torch.Generator(dev).manual_seed(int(rng.integers(1<<40)));s.st=st;E,W=N*CI,NO*CO;xo,yo=grid(NO,CO);xi,yi=grid(N,CI)
        amp=lambda L:math.tan(math.radians(st.slope*(L/.12)**-st.fall))*L/(2*math.pi)*1.4
        O=field(g,CO,[(L,amp(L)) for L in (.16,.32,.64,1.28,2.56,5.1,10.2,20.5)],NO);A=1+st.soil*field(g,CO,[(.3,.4),(2.,.4),(7.,.5),(24.,.5)],NO);s.crater=[];s.rock=[]
        n=rng.poisson(st.craters*40);D=.25*(1-rng.random(n)*(1-(.25/5.)**1.8))**(-1/1.8);r=6*np.sqrt(rng.random(n))
        for d,q in zip(D,r):a=rng.uniform(0,2*np.pi);s.crater.append((q*np.cos(a),q*np.sin(a),d,.03+.14*rng.random()))
        for x,y,d,p in s.crater:O=O+s._crater(xo-x,yo-y,d,p)
        far=22. if FAST else 40.;m=rng.poisson(st.density*.6*far) if st.rocks!='none' else 0          # rocks beyond the near field, larger ones only
        I=at(O,CO,xi,yi,'bicubic');s.base=float(I[N//2,N//2]);w=((E/2-.15-torch.maximum(xi.abs(),yi.abs()))/.25).clamp(0,1);I=I+w*field(g,CI,[(L,amp(L)) for L in (.012,.02,.04,.08)]);Ai=(at(A,CO,xi,yi)*(1+st.soil*field(g,CI,[(.012,.3),(.05,.3),(.15,.3)]))).clamp(.3,2.)
        k=rng.poisson(st.density*(E*.98)**2) if st.rocks!='none' else 0;D=np.minimum(st.lo*(1-rng.random(k)*(1-(st.lo/st.hi)**st.power))**(-1/st.power),st.hi)
        for d in np.sort(D)[::-1]:x,y=rng.uniform(-E*.48,E*.48,2);s.rock.append((x,y,d,int(rng.integers(1<<40)),st.bright*(1+st.spread*rng.normal())))
        s.farrock=[]
        for _ in range(m):
            q=E*.55+far*rng.random();a=rng.uniform(0,2*np.pi);s.farrock.append((q*np.cos(a),q*np.sin(a),rng.uniform(.15,max(.3,st.hi)),int(rng.integers(1<<40)),st.bright*(1+st.spread*rng.normal())))
        s.O,s.A,s.I,s.Ai=O,A,I,Ai;s.lay()
    @staticmethod
    def _crater(x,y,d,p):r=torch.hypot(x,y)/(d/2);return d*p*(.25*torch.exp(-((r-1.05)/.2)**2)-(1-r*r).clamp(min=0))
    def shape(s,seed,d,x,y):
        """Height of one rock above the soil on local coordinates x, y."""
        r=np.random.default_rng(seed);t=r.uniform(0,2*np.pi);c,q=math.cos(t),math.sin(t);u,v=x*c+y*q,-x*q+y*c
        if s.st.rocks=='mounds':
            p=r.uniform(size=2);e=torch.hypot(u*(.75+.6*p[0]),v)/(d/2);h=d*(.25+.3*p[1])*(1-e*e).clamp(min=0).sqrt()
            if d>=.16:
                cell=float(abs(x[0,1]-x[0,0]));sg=.04/cell;k=int(3*sg)|1
                if sg>.6 and k<min(h.shape):z=torch.exp(-.5*((torch.arange(k,device=dev)-k//2)/sg)**2);z/=z.sum();h=F.conv2d(F.pad(h[None,None],(k//2,)*4),z[None,None,:,None]);h=F.conv2d(h,z[None,None,None])[0,0]
            return h
        u,v=u/d,v/d/r.uniform(.6,1.);n=int(r.integers(6,11));th=(np.arange(n)+r.uniform(-.35,.35,n))*2*np.pi/n;top=r.uniform(.35,.8);P=[]
        for a in th:P.append((r.uniform(.36,.5)-(u*math.cos(a)+v*math.sin(a)))*np.exp(r.uniform(.3,2.1)))
        for _ in range(int(r.integers(2,5))):a=r.uniform(0,2*np.pi);b=r.uniform(0,.7);P.append(top*r.uniform(.75,1.05)-b*(u*math.cos(a)+v*math.sin(a)))
        P=torch.stack(P);tau=s.st.round*r.uniform(.6,1.6);h=-tau*torch.logsumexp(-P/tau,0);g=torch.Generator(dev).manual_seed(seed%(1<<31));m=h.shape[0]
        ext=float(x.max()-x.min())/d;h=h+s.st.rough*r.uniform(.5,1.5)*(white(g,ext/.25*2,m)+.6*white(g,ext/.1*2,m)+.35*white(g,ext/.04*2,m))
        return (h-top*r.uniform(.03,.3))*d
    def put(s,H,A,c,x,y,d,seed,b):
        m=int(math.ceil(1.6*d/c))|1;m=max(m,3);n=len(H);col,row=(n-1)/2+x/c,(n-1)/2-y/c;i0,j0=int(round(row))-m//2,int(round(col))-m//2;a,b_,e,f=max(i0,0),min(i0+m,n),max(j0,0),min(j0+m,n)
        if a>=b_ or e>=f:return
        v=(torch.arange(m,device=dev)-m//2)*c;X=v[None].expand(m,m)+((j0+m//2)-col)*c;Y=-v[:,None].expand(m,m)-((i0+m//2)-row)*c;h=s.shape(seed,d,X,Y)[a-i0:b_-i0,e-j0:f-j0];S=H[a:b_,e:f];ground=S[(h.shape[0]//2),(h.shape[1]//2)] if s.st.rocks=='facets' else None
        if s.st.rocks=='mounds':H[a:b_,e:f]=S+h;return
        z=torch.maximum(S,ground+h+(S-ground)*.3);k=((z-S)/.004).clamp(0,1);H[a:b_,e:f]=z
        if b is not None:up=1-s.st.dust*.6;b=b*(1+.12*white(torch.Generator(dev).manual_seed(seed%(1<<31)+1),max(8,m*c/.03),m)[a-i0:b_-i0,e-j0:f-j0]);A[a:b_,e:f]=A[a:b_,e:f]*(1-k)+k*(b*up+(1-up)*A[a:b_,e:f])
    def lay(s):
        for x,y,d,q,b in s.rock:
            s.put(s.I,s.Ai,CI,x,y,d,q,b)
            if d>.1:s.put(s.O,s.A,CO,x,y,d,q,b)
        for x,y,d,q,b in s.farrock:s.put(s.O,s.A,CO,x,y,d,q,b)
        z=lambda H,c:(lambda g:(-(g[1]),(g[0])))(torch.gradient(H,spacing=c))          # normal components east, north for up = 1
        s.ni,s.no=z(s.I,CI),z(s.O,CO);s.hole=s.O.clone();x,y=grid(NO,CO);s.hole[torch.maximum(x.abs(),y.abs())<N*CI/2-.1]=-1e3
    @staticmethod
    def _shade(H,c,az,el,own=None):
        """Visible share of the solar disk for every cell: running maximum along the direction of the Sun in a turned grid."""
        m=len(H);n=int(m*1.42)|1;x,y=grid(n,c);a=math.radians(az);ex,ey=math.sin(a),math.cos(a);X,Y=x*ex-y*ey,x*ey+y*ex;R=at(H,c,X,Y);out=x.abs()>1e9;L=(m-1)/2*c;R=torch.where((X.abs()>L)|(Y.abs()>L),torch.full_like(R,-1e4),R);B=R if own is None else at(own,c,X,Y);V=0.          # columns run toward the Sun
        for q,w in (((-.12,.5),(.12,.5)) if FAST else ((-.2,.2),(-.08,.3),(.08,.3),(.2,.2))):t=x*math.tan(math.radians(max(el+q,.05)));G=R-t;M=torch.cummax(G.flip(1),1)[0].flip(1);M=torch.cat([M[:,1:],torch.full_like(M[:,:1],-1e9)],1);V=V+w*(M<=B-t+c*.02).float()
        xx,yy=grid(m,c);return at(V,c,xx*ex+yy*ey,-xx*ey+yy*ex)
    def light(s,az,el):
        a,e=math.radians(az),math.radians(el);xi,yi=grid(N,CI);vo=s._shade(s.O,CO,az,el);vi=s._shade(s.I,CI,az,el)*at(s._shade(s.hole,CO,az,el,s.O),CO,xi,yi);return dict(S=(math.cos(e)*math.sin(a),math.cos(e)*math.cos(a),math.sin(e)),vi=vi,vo=vo,az=az,el=el)
    def height(s,x,y):
        q=torch.maximum(x.abs(),y.abs())<N*CI/2-.02
        if bool(q.all()):return at(s.I,CI,x,y)
        if not bool(q.any()):return at(s.O,CO,x,y)
        return torch.where(q,at(s.I,CI,x,y),at(s.O,CO,x,y))
    def shoot(s,eye,target,fov,li,look,roll=0.,res=512,fine=1.):
        """Radiance of one photograph and the mask of ground."""
        e=torch.tensor(eye,device=dev,dtype=torch.float32);f=torch.tensor(target,device=dev,dtype=torch.float32)-e;f=f/f.norm();r=torch.linalg.cross(f,torch.tensor([0,0,1.],device=dev));r=r/r.norm();u=torch.linalg.cross(r,f);c,q=math.cos(math.radians(roll)),math.sin(math.radians(roll));r,u=c*r+q*u,c*u-q*r
        t=math.tan(math.radians(fov/2));v=((torch.arange(res,device=dev)+.5)/res*2-1)*t;R=f+v[None,:,None]*r-v[:,None,None]*u;R=(R/R.norm(dim=-1,keepdim=True)).reshape(-1,3);n=len(R);hit=torch.zeros(n,device=dev);go=torch.arange(n,device=dev);last=torch.full((n,),.25,device=dev);top=float(max(s.I.max(),s.base+3.));T=.35;near_top=float(max(s.I.max(),s.O[(s.hole<-900)].max()));dn=float(-R[:,2].min());up_=float(R[:,2].max());T=max(T,min((eye[2]-near_top)/max(dn,1e-3)*.98,3.)) if up_<-.2 else T
        while T<90 and len(go):
            step=(.0022 if T<8 else .005)*fine;k=48;tt=T*torch.exp(torch.arange(1,k+1,device=dev)*step);Q=R[go];X,Y,Z=(e[j]+Q[:,j:j+1]*tt for j in range(3));b=Z<s.height(X,Y);h=b.any(1);i=b.float().argmax(1)
            if h.any():
                g=go[h];lo=torch.where(i[h]>0,tt[(i[h]-1).clamp(min=0)],last[g]);hi=tt[i[h]];q_=R[g]
                for _ in range(6):m=(lo+hi)/2;w=(e[2]+q_[:,2]*m)<s.height(e[0]+q_[:,0]*m,e[1]+q_[:,1]*m);hi=torch.where(w,m,hi);lo=torch.where(w,lo,m)
                hit[g]=hi
            last[go]=tt[-1];go=go[~h];T=float(tt[-1]);go=go[(e[2]+R[go,2]*T)<top] if T>2 else go
        near=hit>0;X,Y=e[0]+R[:,0]*hit,e[1]+R[:,1]*hit;q=torch.maximum(X.abs(),Y.abs())<N*CI/2-.02;pick=lambda a,b:torch.where(q,at(a,CI,X,Y),at(b,CO,X,Y));nx,ny,vis,alb=pick(s.ni[0],s.no[0]),pick(s.ni[1],s.no[1]),pick(li['vi'],li['vo']),pick(s.Ai,s.A);w=1/torch.sqrt(1+nx*nx+ny*ny);S=li['S'];ci=(nx*S[0]+ny*S[1]+S[2])*w;ce=(-(nx*R[:,0]+ny*R[:,1]+R[:,2])*w).clamp(min=.02);ci=.02*F.softplus(ci/.02);val=alb*(2*vis*ci/(ci+ce)+look['amb'])
        Sd=torch.tensor(S,device=dev,dtype=torch.float32);a=torch.arccos((-(R@Sd)).clamp(-1,1));val=val*(torch.exp(-look['beta']*a)*(1+look['B0']/(1+torch.tan(a.clamp(max=3.)/2)/look['h']))/(1+look['B0']*.12))**look['mix'];val=torch.where(near,val,torch.zeros_like(val))
        off=math.degrees(math.acos(max(-1.,min(1.,float(f@Sd)))))
        if look['veil']>0 and off<75:
            x0=torch.rad2deg(torch.arccos((R@Sd).clamp(-1,1)));L=look['veil']*(.35 if off>33 else 1.);val=val+L*(3/(x0+3))**look['p']+L*.12*max(0.,(75-off)/75)
            if look['ghost'] and off<45:
                sx,sy=float(Sd@r)/max(float(Sd@f),.3)/t,-float(Sd@u)/max(float(Sd@f),.3)/t;yy,xx=torch.meshgrid(v/t,v/t,indexing='ij')
                for k_,rad,am in look['gh']:val=val+(am*look['veil']*(torch.hypot(xx+k_*sx,yy+k_*sy)<rad)).reshape(-1)
        return val.reshape(res,res),near.reshape(res,res)
def look(rng):return dict(amb=10**rng.uniform(-2.3,-1.1),beta=rng.uniform(.2,1.3),B0=rng.uniform(0,1.),h=rng.uniform(.02,.09),mix=rng.uniform(.5,.9),veil=10**rng.uniform(-1.8,0.) if rng.random()<.85 else 0.,p=rng.uniform(1.,2.),ghost=rng.random()<.6,gh=[(rng.uniform(-1.2,1.2),rng.uniform(.02,.25),rng.uniform(.03,.3)) for _ in range(4)],level=rng.uniform(.45,.95),gamma=1/rng.uniform(1.,2.4),noise=rng.uniform(.002,.02),blur=rng.uniform(.3,1.1),vig=rng.uniform(0,.3),each=rng.uniform(0,.4))
def develop(rng,V,lk):
    """Digital exposure: bright parts to a chosen level, a power curve, noise."""
    q=[float(torch.quantile(v[::4,::4].reshape(-1),.95)) for v in V];m=float(np.exp(np.mean(np.log(np.maximum(q,1e-4)))));out=[];g=torch.Generator(dev).manual_seed(int(rng.integers(1<<40)));y,x=torch.meshgrid(*(torch.linspace(-1,1,V[0].shape[0],device=dev),)*2,indexing='ij')
    for v,a in zip(V,q):
        e=m**(1-lk['each'])*max(a,1e-4)**lk['each'];v=(v/e*lk['level']*(1-lk['vig']*(x*x+y*y)/2)).clamp(0,1);s=lk['blur'];k=torch.exp(-.5*(torch.arange(-3,4,device=dev)/s)**2);k=k/k.sum();v=F.conv2d(F.pad(v[None,None],(3,)*4,mode='replicate'),(k[:,None]*k)[None,None])[0,0];v=(v+lk['noise']*torch.randn(v.shape,device=dev,generator=g)*(v+.05).sqrt()).clamp(0,1)**lk['gamma'];out.append((255*v).byte().cpu().numpy())
    return out
