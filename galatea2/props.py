"""Things that people bring to the Moon, as simple solids: a lander, a rover, astronauts, instruments, tools, cables, footprints and wheel tracks. Sizes are those of published dimensions to the nearest few centimeters or free round numbers. No photograph was measured.
Every solid is a list of quadrilaterals (faces,4,3) in meters, axes east, north and up, with gray level, gloss and whether the back may be skipped."""
import numpy as np,cv2
class Mesh:
    def __init__(s):s.q=[];s.g=[];s.s=[];s.c=[]
    def add(s,q,g,gloss=0.,closed=True):q=np.asarray(q,float).reshape(-1,4,3);n=len(q);s.q.append(q);s.g.append(np.broadcast_to(np.asarray(g,float),n).copy());s.s.append(np.full(n,gloss));s.c.append(np.full(n,closed));return s
    def pack(s):return np.concatenate(s.q),np.concatenate(s.g),np.concatenate(s.s),np.concatenate(s.c)
def turn(p,yaw):a=np.deg2rad(yaw);c,s=np.cos(a),np.sin(a);p=np.asarray(p,float);return np.stack([p[...,0]*c+p[...,1]*s,-p[...,0]*s+p[...,1]*c,p[...,2]],-1)
def box(c,size,yaw=0.):
    x,y,z=np.asarray(size,float)/2;v=np.array([[-x,-y,-z],[x,-y,-z],[x,y,-z],[-x,y,-z],[-x,-y,z],[x,-y,z],[x,y,z],[-x,y,z]]);f=[[0,3,2,1],[4,5,6,7],[0,1,5,4],[1,2,6,5],[2,3,7,6],[3,0,4,7]];return turn(v[f],yaw)+np.asarray(c,float)
def rod(a,b,r0,r1=None,n=6,caps=True):
    a,b=np.asarray(a,float),np.asarray(b,float);r1=r0 if r1 is None else r1;w=b-a;w=w/max(np.linalg.norm(w),1e-9);u=np.cross(w,[0,0,1.] if abs(w[2])<.9 else [1.,0,0]);u/=np.linalg.norm(u);v=np.cross(w,u);t=np.arange(n+1)*2*np.pi/n;k=np.cos(t)[:,None]*u+np.sin(t)[:,None]*v;A,B=a+r0*k,b+r1*k;q=[np.stack([A[:-1],A[1:],B[1:],B[:-1]],1)]
    if caps:q+=[np.stack([np.broadcast_to(B.mean(0) if False else b,(n,3)),B[:-1],B[1:],np.broadcast_to(b,(n,3))],1),np.stack([np.broadcast_to(a,(n,3)),A[1:],A[:-1],np.broadcast_to(a,(n,3))],1)]
    return np.concatenate(q)
def ball(c,r,n=10,m=6,yaw=0.):
    t=np.arange(n+1)*2*np.pi/n;p=np.linspace(-np.pi/2,np.pi/2,m+1);r=np.broadcast_to(np.asarray(r,float),3);P=np.stack([np.cos(p)[:,None]*np.cos(t)*r[0],np.cos(p)[:,None]*np.sin(t)*r[1],np.sin(p)[:,None]*np.ones(n+1)*r[2]],-1);return turn(np.stack([P[:-1,:-1],P[:-1,1:],P[1:,1:],P[1:,:-1]],2).reshape(-1,4,3),yaw)+np.asarray(c,float)
def foil(rng,q,k=5,amp=.03):
    """A crinkled sheet: every quadrilateral cut into k by k with bent normals."""
    u=np.linspace(0,1,k+1);U,V=np.meshgrid(u,u);out=[]
    for f in q:
        P=(1-U)[...,None]*(1-V)[...,None]*f[0]+U[...,None]*(1-V)[...,None]*f[1]+U[...,None]*V[...,None]*f[2]+(1-U)[...,None]*V[...,None]*f[3];P[1:-1,1:-1]+=rng.normal(0,amp*np.sqrt(np.linalg.norm(np.cross(f[1]-f[0],f[3]-f[0]))+1e-9),(k-1,k-1,3));out.append(np.stack([P[:-1,:-1],P[:-1,1:],P[1:,1:],P[1:,:-1]],2).reshape(-1,4,3))
    return np.concatenate(out)
def lander(rng):
    m=Mesh();w=rng.uniform(1.95,2.2);t=np.deg2rad(np.arange(8)*45+22.5);r=w/np.cos(np.pi/8);oc=np.c_[r*np.cos(t),r*np.sin(t)];nx=np.roll(oc,-1,0);lo,hi=1.45,3.05
    for i in range(8):q=np.array([[*oc[i],lo],[*nx[i],lo],[*nx[i],hi],[*oc[i],hi]]);g=rng.choice([60,110,150,190]);m.add(foil(rng,[q],6,.035),g*rng.uniform(.8,1.2,36),rng.uniform(.2,.9))
    m.add([[[*oc[i],hi],[*nx[i],hi],[0,0,hi],[0,0,hi]] for i in range(8)],70);m.add([[[*nx[i],lo],[*oc[i],lo],[0,0,lo],[0,0,lo]] for i in range(8)],25);m.add(rod([0,0,.5],[0,0,1.45],.75,.3,10),35)
    for a in range(4):
        d=np.array([np.cos(a*np.pi/2),np.sin(a*np.pi/2)]);n=np.array([-d[1],d[0]]);P=lambda s,z,k=0.:[*(d*s+n*k),z];g=rng.uniform(90,200);m.add(rod(P(2.3,2.7),P(4.2,.15),.09,.07),g,.5);m.add(rod(P(4.3,0.02),P(4.3,.16),.47,.4,12),g*.9,.3)
        for k in (-1,1):m.add(rod(P(2.,1.6,k*.9),P(3.4,1.2),.05),g*.8,.4);m.add(rod(P(2.05,2.95,k*.6),P(3.2,1.45),.04),g*.8,.4)
    for k in (-.23,.23):m.add(rod([2.45,k,2.7],[4.0,k,.75],.02),170)
    for s in np.linspace(0,1,9):m.add(rod([2.45+1.55*s,-.23,2.7-1.95*s],[2.45+1.55*s,.23,2.7-1.95*s],.015,n=4),170)
    m.add(box([2.55,0,3.0],[.9,.9,.05]),150);g=rng.uniform(120,190)
    m.add(foil(rng,box([.35,0,4.3],[2.3,2.3,2.2])[1:],3,.02),g*rng.uniform(.85,1.15,45),.25);m.add(foil(rng,box([-1.35,0,4.4],[1.1,2.2,1.7]),3,.02),g*.85*rng.uniform(.85,1.15,54),.25);m.add(rod([1.3,0,4.2],[1.95,0,4.2],1.15,.85,10),g*1.05,.1)
    for k in (-1,1):m.add([[[1.99,k*.25,4.5],[1.99,k*.75,4.55],[1.9,k*.6,4.95],[1.96,k*.25,4.9]]],15,.9,False);m.add(ball([-.2,k*1.75,4.0],[.75,.65,.75],10,6),g*.95,.1)
    m.add(box([1.96,0,3.65],[.08,.82,.82]),30)
    for sx in (-1,1):
        for sy in (-1,1):
            c=np.array([sx*1.6+.1,sy*1.75,4.75]);m.add(rod([c[0]*.7,c[1]*.7,4.75],c,.05),110);m.add(box(c,[.25,.25,.3]),130)
            for d in ([.28,0,0],[-.28,0,0],[0,0,.32],[0,0,-.32]):m.add(rod(c,c+d,.05,.11,8),90,.3)
    m.add(rod([-.3,0,5.4],[-.3,0,5.75],.42,.4,12),100);d=np.array([-.2,-1.5,6.3]);m.add(rod([-.2,-1.,5.3],d,.03),140);dish(m,rng,d,.33,rng.uniform(0,360),30);m.add(rod([.9,.9,5.3],[.9,1.2,6.9],.012),150);m.add(rod([1.3,0,5.4],[1.3,0,5.9],.2,.33,10),160);return m
def dish(m,rng,c,r,yaw,up,n=14,g=None):
    """A shallow bowl on a stem."""
    e=np.deg2rad(up);w=turn(np.array([0,np.cos(e),np.sin(e)]),yaw);u=np.cross(w,[0,0,1.]);u/=np.linalg.norm(u);v=np.cross(u,w);t=np.arange(n+1)*2*np.pi/n;g=rng.uniform(110,190) if g is None else g
    ring=lambda s:np.asarray(c)+w*(.35*r*s*s)+s*r*(np.cos(t)[:,None]*u+np.sin(t)[:,None]*v)
    for a,b in ((0.,.5),(.5,1.)):A,B=ring(a),ring(b);m.add(np.stack([A[:-1],A[1:],B[1:],B[:-1]],1),g*rng.uniform(.85,1.1,n),.2,False)
    m.add(rod(np.asarray(c),np.asarray(c)+w*.55*r,.03*r+.01),90)
def rover(rng):
    m=Mesh();g=rng.uniform(110,170)
    for sx in (-1,1):
        for sy in (-1,1):
            c=np.array([sx*.92,sy*1.15,.41]);m.add(rod(c-[.115,0,0],c+[.115,0,0],.41,n=18),rng.uniform(70,110),.1);m.add(rod(c-[.12,0,0],c+[.12,0,0],.2,n=12),g,.3);t=np.deg2rad(np.linspace(-20,200,8));a=np.c_[np.zeros(8),.47*np.cos(t),.47*np.sin(t)]+c;m.add(np.stack([a[:-1]-[.15,0,0],a[1:]-[.15,0,0],a[1:]+[.15,0,0],a[:-1]+[.15,0,0]],1),rng.uniform(90,160),.2,False)
    m.add(box([0,0,.45],[1.4,2.7,.1]),g*.7,.2);m.add(box([0,1.25,.62],[1.3,.6,.3]),g,.2);m.add(box([0,.15,.95],[.35,.1,.3]),60);m.add(box([0,.35,.8],[.12,.3,.4]),90)
    for s in (-1,1):m.add(box([s*.4,-.35,.72],[.5,.5,.06]),140);m.add(box([s*.4,-.62,1.0],[.5,.05,.55]),140);m.add(rod([s*.65,-.6,.5],[s*.65,-.6,1.25],.02),160)
    m.add(box([0,-1.15,.95],[1.25,.45,.8]),rng.uniform(80,150),.1)
    for _ in range(rng.integers(2,6)):x=rng.uniform(-.6,.6);m.add(rod([x,-1.2,1.2],[x+rng.normal(0,.05),-1.2,rng.uniform(1.4,1.9)],.012,n=4),170)
    a=np.array([-.45,1.35,.7]);m.add(rod(a,a+[0,0,1.3],.025),150);dish(m,rng,a+[0,0,1.35],.48,rng.uniform(0,360),rng.uniform(20,75),16);m.add(rod([.5,1.4,.7],[.5,1.4,1.15],.03),150);m.add(box([.5,1.45,1.25],[.2,.42,.17],rng.uniform(0,360)),190,.5);m.add(rod([.75,-.1,.7],[.75,-.1,1.6],.015),160);m.add(rod([.75,-.1,1.6],[.75,-.1,1.68],.1,.02,8),160);return m
def person(rng):
    m=Mesh();g=rng.uniform(165,225);st=rng.uniform(-.25,.25);bend=rng.uniform(0,.35) if rng.random()<.5 else 0.;h=1.0-bend*.2;hip=lambda s:np.array([s*.15,0,h*.92]);F=lambda s:np.array([s*.17,s*st,.0]);lean=np.array([0,bend*.7,0])
    for s in (-1,1):
        k=(hip(s)+F(s))/2+[0,.1+bend*.25,.02];m.add(rod(hip(s),k,.135,.115,9),g);m.add(rod(k,F(s)+[0,0,.12],.115,.1,9),g*.97);m.add(ball(F(s)+[0,.05,.08],[.085,.18,.085],8,5),g*.7)
    c=np.array([0,0,h*.92]);t=c+lean*.55+[0,0,.55-bend*.1];m.add(rod(c-[0,0,.05],t,.21,.24,10),g);m.add(ball(t+lean*.2+[0,.02,.2],[.17,.18,.19],12,8),g*1.02,.3);m.add(ball(t+lean*.2+[0,.085,.2],[.145,.135,.13],10,6),40,1.);m.add(foil(rng,box(t+lean*.05+[0,-.31,-.12],[.48,.26,.68]),2,.02),g*rng.uniform(.9,1.08,24));m.add(box(t+lean*.05+[0,-.31,.33],[.46,.24,.2]),g*.95);m.add(box(t+[0,.25,-.18],[.3,.16,.16]),g*.8)
    for s in (-1,1):
        a=t+np.array([s*.27,0,-.03]);e=a+[s*rng.uniform(.03,.18),rng.uniform(-.02,.2),-.28];w=e+[-s*rng.uniform(0,.12),rng.uniform(.1,.28),rng.uniform(-.2,.15)];m.add(rod(a,e,.095,.085,8),g);m.add(rod(e,w,.085,.07,8),g*.97);m.add(ball(w,[.065,.065,.07],7,4),g*.55)
        if rng.random()<.3:m.add(rod(w,w+[rng.normal(0,.2),rng.uniform(.1,.5),-rng.uniform(.3,.9)],.012,n=4),170)
    return m
def gnomon(rng):
    m=Mesh();a=rng.uniform(0,120);t=np.array([0,0,.32])
    for k in range(3):m.add(rod(t,turn(np.array([0,.28,0.]),a+120*k),.008,n=4),150)
    m.add(rod([0,0,.1],[0,0,.62],.012,n=6),180);b=turn(np.array([[-.05,.3,0],[.05,.3,0]]),a)
    for i in range(4):p=turn(np.array([[-.05,.05+i*.06,.27-i*.055],[.05,.05+i*.06,.27-i*.055],[.05,.11+i*.06,.215-i*.055],[-.05,.11+i*.06,.215-i*.055]]),a);m.add([p],[40,90,150,230][i],0.,False)
    return m
def stick(rng):
    """A scoop, tongs or core tube standing in the ground or lying on it."""
    m=Mesh();l=rng.uniform(.6,1.1);a=rng.uniform(0,360);e=rng.uniform(55,95) if rng.random()<.6 else rng.uniform(2,8);d=turn(np.array([0,np.cos(np.deg2rad(e)),np.sin(np.deg2rad(e))]),a);m.add(rod([0,0,.0],d*l,.014,n=6),rng.uniform(140,200),.3)
    if rng.random()<.5:m.add(box(d*l,[.12,.05,.05],a),rng.uniform(90,190))
    return m
def flag(rng):
    m=Mesh();a=rng.uniform(0,360);m.add(rod([0,0,0],[0,0,2.1],.014,n=6),180);k=9;x=np.linspace(0,1.25,k);w=.06*np.sin(x*rng.uniform(4,9)+rng.uniform(0,6));P=lambda z:turn(np.c_[x,w*(1 if z>1.6 else 1.3),np.full(k,z)],a)
    for i in range(6):A,B=P(1.3+.13*i),P(1.43+.13*i);m.add(np.stack([A[:-1],A[1:],B[1:],B[:-1]],1),(90 if i%2 else 200)*rng.uniform(.9,1.1,k-1),0.,False)
    return m
def station(rng):
    """A field of instruments with cables: list of (mesh, east, north)."""
    out=[];c=Mesh();g=rng.uniform(130,210);c.add(foil(rng,box([0,0,.35],[.62,.66,.5]),3,.03),g*rng.uniform(.8,1.1,54),.5);c.add(box([0,0,.66],[.75,.8,.05]),220);c.add(rod([.2,.2,.65],[.2,.25,1.75],.02,n=6),190);out.append((c,0.,0.));r=Mesh();r.add(rod([0,0,.12],[0,0,.55],.1,n=10),40)
    for k in range(8):r.add([turn(np.array([[.1,0,.14],[.24,0,.14],[.24,0,.52],[.1,0,.52]]),45*k)],45,0.,False)
    a=rng.uniform(0,360);p=turn(np.array([0,rng.uniform(2.5,4),0]),a);out.append((r,p[0],p[1]))
    for _ in range(rng.integers(2,6)):
        q=turn(np.array([0,rng.uniform(2.5,18),0]),rng.uniform(0,360));m=Mesh();s=rng.uniform(.12,.45,3);m.add(foil(rng,box([0,0,s[2]/2+.1],s,rng.uniform(0,90)),2,.03),rng.uniform(80,225)*rng.uniform(.85,1.1,24),rng.uniform(0,.8))
        for k in range(3):m.add(rod([0,0,.12],turn(np.array([0,max(s)*.6,0.]),120*k),.012,n=4),150)
        if rng.random()<.4:m.add([[[-.5,-.5,.015],[.5,-.5,.015],[.5,.5,.015],[-.5,.5,.015]]],rng.uniform(170,240),.6,False)
        out.append((m,q[0],q[1]));out.append((cable(rng,q[:2]),0.,0.))
    return out
def cable(rng,end,start=(0.,0.)):
    n=14;t=np.linspace(0,1,n)[:,None];s,e=np.asarray(start,float),np.asarray(end,float);d=e-s;p=s+t*d+np.array([-d[1],d[0]])/max(np.hypot(*d),1e-6)*(.35*np.sin(t*np.pi*rng.integers(1,4))*rng.uniform(-1,1)+.05*np.cumsum(rng.normal(0,1,(n,1)),0)*np.sin(t*np.pi));w=.03;u=np.gradient(p,axis=0);u/=np.maximum(np.hypot(*u.T),1e-6)[:,None];o=np.c_[-u[:,1],u[:,0]]*w/2;A,B=np.c_[p-o,np.full(n,.02)],np.c_[p+o,np.full(n,.02)];return Mesh().add(np.stack([A[:-1],A[1:],B[1:],B[:-1]],1),rng.choice([60,190]),0.,False)
def small(rng):
    """Bags, boxes, tool carrier, camera on a tripod, a sheet on a pole."""
    m=Mesh();k=rng.integers(5)
    if k==0:
        for _ in range(rng.integers(1,4)):s=rng.uniform(.1,.35,3);m.add(foil(rng,box([rng.normal(0,.3),rng.normal(0,.3),s[2]/2],s,rng.uniform(0,90)),2,.06),rng.uniform(120,240)*rng.uniform(.8,1.1,24),.2)
    elif k==1:
        for i in range(3):m.add(rod([0,0,1.2],turn(np.array([0,.5,0]),120*i),.015,n=5),170)
        m.add(box([0,0,1.3],[.15,.4,.12],rng.uniform(0,360)),200,.3)
    elif k==2:
        m.add(rod([0,0,0],[0,0,1.6],.014,n=5),170);m.add(foil(rng,[turn(np.array([[-.16,.02,.2],[.16,.02,.2],[.16,.02,1.55],[-.16,.02,1.55]]),rng.uniform(0,360))],4,.02),220,.9,False)
    elif k==3:
        a=rng.uniform(0,360);b=Mesh();P=lambda v:turn(np.array(v,float),a)
        for v in ([-.25,-.3],[.25,-.3],[0,.35]):m.add(rod(P([*v,0]),P([v[0]*.6,v[1]*.6,.8]),.013,n=4),170)
        for i in range(4):m.add(rod(P([-.2+.13*i,0,.3]),P([-.2+.13*i,.02,rng.uniform(.8,1.1)]),.02,n=5),rng.uniform(110,200))
        m.add(box(P([0,0,.45]),[.4,.35,.25],a),rng.uniform(90,170))
    else:m.add(box([0,0,.35],[.5,.4,.6],rng.uniform(0,90)),rng.uniform(90,220));m.add(rod([0,0,.65],[0,0,.95],.02),160)
    return m
MAKE=dict(lander=lander,rover=rover,person=person,gnomon=gnomon,stick=stick,flag=flag,small=small)
class Prop:
    """A solid standing at (east, north) with its base on the ground there."""
    def __init__(s,kind,mesh,at,yaw):q,s.g,s.s,s.c=mesh.pack();s.kind=kind;s.q=turn(q,yaw)+np.array([at[0],at[1],0.]);s.at=np.asarray(at,float);s.z=0.
    def move(s,d):s.q=s.q-np.array([d[0],d[1],0.]);s.at=s.at-d;return s
def scenery(rng,kind,center,spread=1.):
    """What stands around a station. kind: lander, rover, field or bare."""
    out=[];put=lambda k,r0,r1,around=center:(lambda a,r:out.append(Prop(k,MAKE[k](rng),np.asarray(around)+[r*np.sin(a),r*np.cos(a)],rng.uniform(0,360))))(rng.uniform(0,2*np.pi),rng.uniform(r0,r1)*spread)
    if kind=='lander':
        put('lander',9,55);L=out[-1].at
        if rng.random()<.6:put('flag',4,14,L)
        [put('small',3,12,L) for _ in range(rng.integers(1,5))]
    if kind in ('lander','field') and (kind=='field' or rng.random()<.3):
        a,r=rng.uniform(0,2*np.pi),rng.uniform(3,25);c=np.asarray(center)+[r*np.sin(a),r*np.cos(a)];y=rng.uniform(0,360)
        for m,x,z in station(rng):p=Prop('field',m,(0.,0.),0.);p.q=turn(p.q+np.array([x,z,0.]),y)+np.array([*c,0.]);p.at=turn(np.array([x,z,0.]),y)[:2]+c;out.append(p)
    if kind=='rover' or (kind!='bare' and rng.random()<.4):put('rover',3.5,28)
    [put('small',2,15) for _ in range(rng.integers(0,3))];return out
def sprinkle(rng,at):
    """Tools and people near the places where samples are taken."""
    out=[]
    for p in at:
        for k,q in (('gnomon',.45),('stick',.35),('person',.3),('small',.12)):
            if rng.random()<q:a,r=rng.uniform(0,2*np.pi),rng.uniform(1.6,3.8) if k!='person' else rng.uniform(2.2,12);out.append(Prop(k,MAKE[k](rng),np.asarray(p)+[r*np.sin(a),r*np.cos(a)],rng.uniform(0,360)))
    return out
def paint(val,near,props,eye,Q,fo,pp,dist,S,amb,seen,look):
    """Draws the solids into the radiance val. dist: distance of the ground along every ray, infinite for the sky."""
    c2=[];
    for p in props:
        P=p.q-[eye[0],eye[1],eye[2]-p.z];W=P[...,[0,2,1]]@Q
        if (W[...,2].max()<.3) or np.hypot(*(p.at-eye[:2]))>400:continue
        n=np.cross(P[:,1]-P[:,0],P[:,2]-P[:,0]);b=np.cross(P[:,2]-P[:,0],P[:,3]-P[:,0]);n=np.where(np.linalg.norm(n,axis=1,keepdims=True)<1e-9,b,n);n/=np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-12);m=P.mean(1);v=-m/np.linalg.norm(m,axis=1,keepdims=True);f=(n*v).sum(1);n=np.where((f<0)[:,None]&~p.c[:,None],-n,n);k=((f>0)|~p.c)&(W[...,2].min(1)>.25)
        if not k.any():continue
        s=np.array([S[0],S[2],S[1]]);l=np.clip((n@s),0,None);h=s+v;h/=np.linalg.norm(h,axis=1,keepdims=True);sp=np.clip((n*h).sum(1),0,None)**24*p.s*1.8;g=p.g/200.*(l*seen*1.25+amb+.10*seen*(.55-.45*n[:,2]))+sp*seen;z=np.linalg.norm(m,axis=1);uv=np.stack([W[...,0]/np.maximum(W[...,2],.05)*fo+255.5+pp[0],-W[...,1]/np.maximum(W[...,2],.05)*fo+255.5-pp[1]],-1);k&=(uv[...,0].max(1)>0)&(uv[...,0].min(1)<511)&(uv[...,1].max(1)>0)&(uv[...,1].min(1)<511)&(np.abs(uv).max((1,2))<6000);c2.append((z[k],uv[k],g[k]))
    if not c2:return val,near
    z,uv,g=(np.concatenate([c[i] for c in c2]) for i in range(3))
    if not len(z):return val,near
    lo=np.maximum(np.floor(uv.min((0,1))-1).astype(int),0);hi=np.minimum(np.ceil(uv.max((0,1))+2).astype(int),512);w,h=hi-lo
    if w<2 or h<2:return val,near
    K=2;C=np.zeros((h*K,w*K),'f');Z=np.full((h*K,w*K),1e6,'f');A=np.zeros((h*K,w*K),'f');pt=np.rint(((uv-lo+.5)*K-.5)*16).astype('i4')
    for i in np.argsort(-z):cv2.fillConvexPoly(C,pt[i],float(g[i]),cv2.LINE_8,4);cv2.fillConvexPoly(Z,pt[i],float(z[i]),cv2.LINE_8,4);cv2.fillConvexPoly(A,pt[i],1.,cv2.LINE_8,4)
    s=(slice(lo[1],hi[1]),slice(lo[0],hi[0]));D=np.repeat(np.repeat(dist[s],K,0),K,1);A*=(Z<D+.35);C*=A;r=lambda a:cv2.resize(a,(w,h),interpolation=cv2.INTER_AREA);A,C=r(A),r(C);val[s]=val[s]*(1-A)+C;near[s]|=A>.5;return val,near
def shade(X,Y,Zg,props,az,el,dark):
    """Share of light that reaches ground points X, Y at heights Zg past the solids."""
    a,e=np.deg2rad([az,el]);out=None;ST=.03
    for p in props:
        t=p.q[...,0]*np.cos(a)-p.q[...,1]*np.sin(a);s=p.q[...,0]*np.sin(a)+p.q[...,1]*np.cos(a);w=-s*np.sin(e)+(p.q[...,2]+p.z)*np.cos(e);st=max(ST,np.ptp(t)/500,np.ptp(w)/500);t0,w0=t.min()-4*st,w.min()-4*st;n=int(np.ptp(t)/st)+9;h=int(np.ptp(w)/st)+9;m=np.zeros((h,n),'f')
        for f in np.rint(np.stack([(t-t0)/st,(w-w0)/st],-1)*16).astype('i4'):cv2.fillConvexPoly(m,f,1.,cv2.LINE_8,4)
        m=cv2.GaussianBlur(m,(0,0),1.1);x=((X*np.cos(a)-Y*np.sin(a)-t0)/st).astype('f');sg=X*np.sin(a)+Y*np.cos(a);y=((-sg*np.sin(e)+Zg*np.cos(e)-w0)/st).astype('f')
        if x.max()<0 or x.min()>n or y.max()<0 or y.min()>h:continue
        k=cv2.remap(m,x,y,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)*(sg<s.max()+.05);out=k if out is None else np.maximum(out,k)
    return None if out is None else 1-(1-dark)*np.clip(out*1.15,0,1)
# ---------------------------------------------------------------- traces in the ground
def walks(rng,places,n):
    """Footprints (east, north, direction in degrees) of people who go to and fro between places."""
    P=[]
    for _ in range(n):
        a,b=places[rng.integers(len(places))],places[rng.integers(len(places))]+rng.normal(0,4,2);L=max(np.hypot(*(b-a)),1.);m=int(L/rng.uniform(.45,.75))+2;t=np.linspace(0,1,m)[:,None];w=np.cumsum(rng.normal(0,.05,(m,2)),0);p=a+t*(b-a)+w-t*w[-1];d=np.gradient(p,axis=0);y=np.rad2deg(np.arctan2(d[:,0],d[:,1]));s=np.where(np.arange(m)%2,1,-1)*.13;P.append(np.c_[p[:,0]+s*np.cos(np.deg2rad(y)),p[:,1]-s*np.sin(np.deg2rad(y)),y+rng.normal(0,8,m)])
    for q in places:m=rng.integers(6,45);P.append(np.c_[q+rng.normal(0,rng.uniform(.5,1.6),(m,2)),rng.uniform(0,360,m)])
    return np.concatenate(P)
def drives(rng,places,n):
    """Wheel tracks as polylines of the middle between both wheels."""
    out=[]
    for _ in range(n):c=places[rng.integers(len(places))]+rng.normal(0,5,2);a=rng.uniform(0,2*np.pi);h=a+np.cumsum(rng.normal(0,.035,240))+np.linspace(-1,1,240)*rng.normal(0,.6);p=np.cumsum(np.c_[np.sin(h),np.cos(h)]*.5,0);out.append(p-p[120]+c)
    return out
def sole():
    """Relief of a boot print in 1 cm cells, 37 by 19, meters."""
    y,x=np.mgrid[-18:19,-9:10]*.01;w=(.066+.01*np.cos(y*16))*np.sqrt(np.clip(1-(np.abs(y)/.162)**5,0,1));d=np.where(np.abs(y)<.158,np.abs(x)-w,np.maximum(np.abs(x),np.abs(y)-.155));m=np.clip(.5-d/.03,0,1);return (-m*(.013+.004*np.sign(np.sin(y*2*np.pi/.024)))+.006*np.exp(-((d-.018)/.012)**2)).astype('f'),m.astype('f')
SOLE=sole()
def press(z,alb,st,mid,prints,tracks,dark,depth=1.):
    """Presses prints and tracks into a square height field z with cells st around the place mid, and darkens its albedo."""
    n=len(z);c=(n-1)/2
    if st<.03:
        k=(np.abs(prints[:,:2]-mid)<c*st-.3).all(1);D,M=SOLE
        for x,y,a in prints[k]:
            j,i=c+(x-mid[0])/st,c-(y-mid[1])/st;j0,i0=int(j)-22,int(i)-22;R=cv2.getRotationMatrix2D((9,18),-a,1.);R[:,2]+=[j-j0-9,i-i0-18];s=(slice(i0,i0+45),slice(j0,j0+45))
            if i0<0 or j0<0 or i0+45>n or j0+45>n:continue
            m=cv2.warpAffine(M,R,(45,45));z[s]=z[s]*(1-.6*m)+(cv2.blur(z[s],(15,15)))*.6*m+depth*cv2.warpAffine(D,R,(45,45));alb[s]*=1-(1-dark)*m
    else:
        q=np.rint(np.c_[c+(prints[:,0]-mid[0])/st,c-(prints[:,1]-mid[1])/st]*8).astype(int)
        if st<.1:
            m=np.zeros((n,n),'f')
            for (j,i),a in zip(q,prints[:,2]):
                if -20<j<n*8+20 and -20<i<n*8+20:t=np.deg2rad(a);d=np.array([np.sin(t),-np.cos(t)])*.11/st*8;cv2.line(m,tuple(np.rint([j-d[0],i-d[1]]).astype(int).tolist()),tuple(np.rint([j+d[0],i+d[1]]).astype(int).tolist()),1.,2,cv2.LINE_8,3)
            m=cv2.GaussianBlur(m,(0,0),.6);z-=.008*depth*m;alb*=1-(1-dark)*np.clip(m,0,1)
    if st<.1:
        m=np.zeros((n,n),'f');wd=max(1,int(round(.23/st)))
        for p in tracks:
            d=np.gradient(p,axis=0);d/=np.maximum(np.hypot(*d.T),1e-6)[:,None];o=np.c_[d[:,1],-d[:,0]]*.915
            for s in (-1,1):e=p+s*o;l=np.rint(np.c_[c+(e[:,0]-mid[0])/st,c-(e[:,1]-mid[1])/st]*8).astype('i4');cv2.polylines(m,[l[:,None]],False,1.,wd,cv2.LINE_8,3)
        if m.any():
            if st<.03:m=cv2.GaussianBlur(m,(0,0),1.5);y,x=np.mgrid[:n,:n];z-=depth*m*(.011+.004*np.sin((x+y)*2*np.pi*st/.07)*(np.sin((x-y)*2*np.pi*st/.09)>0));z+=depth*.006*np.clip(cv2.GaussianBlur(m,(0,0),5)-m,0,1)
            else:m=cv2.GaussianBlur(m,(0,0),.5);z-=.009*depth*m
            alb*=1-(1-dark)*np.clip(m,0,1)
