"""Two visits to the same ground, photographed by people. Run from the original dense/ tools after ground.py.   MODE=panorama|documents python film_visits.py OUTDIR BLOCK...
Old visit: a hand-held panorama of 8 to 20 photographs from 1.35 to 1.7 m above ground, a full turn in 70% of the cases. New visit: another such panorama, or documentation photographs (documents).
Documentation follows the published rule of the Apollo surface procedures: a sample is photographed from 11 feet along the shadows, twice from 7 feet across them, and from about 15 feet with the horizon or the vehicle in view. Two to four such spots lie within some 5 m of the middle of the visit, which is up to 20 m from the panorama. About half of these photographs show no sky.
Equipment, people, footprints and wheel tracks come from props.py, the film from develop() below. Every range is a round number or a published dimension. No setting was compared with Apollo photographs or with a score on them.
map/ref{block}_{station}.npz and query/obs{block}_{station}.npz have the format of ../revisit/visits.py. The matcher is told 1.55 m for every camera."""
import sys,os
from pathlib import Path
G2=Path(__file__).resolve().parent;_G=sys.argv[1:];RVS=Path(os.environ.get('REVISIT',G2.parent/'revisit')).resolve();sys.path.insert(0,str(G2));import props as PR
sys.argv=sys.argv[:1];__file__=str(RVS/'visits.py');exec(compile((RVS/'visits.py').read_text().split("\nif __name__=='__main__':")[0].replace("import ground as GR","import ground as GR"),'visits','exec'))
import importlib.util as _iu;_sp=_iu.spec_from_file_location('ground_g2',G2/'ground.py');GR=_iu.module_from_spec(_sp);_sp.loader.exec_module(GR);GROUND=GR;FT=.3048;TOLD=1.55
PROPS=[];OFF=np.zeros(2);LAST={};MADE=dict(PR.MAKE)
_r=_s[_s.index('def radiance('):_s.index('def develop(')]
_r=_swap(_r,"    val=val*look.phase(ray)**look.mix\n","    if PROPS:\n        w=PR.shade(X+OFF[0],Y+OFF[1],np.where(d>0,eye[2]+d*b/np.maximum(np.hypot(a,c),1e-6),-1e4),PROPS,look.az,look.el,0.)\n        if w is not None:val=val*(look.dark*.1+(1-look.dark*.1)*w)\n    val=val*look.phase(ray)**look.mix\n    LAST.update(ground=near.copy(),dist=np.where(d>0,d/np.maximum(np.hypot(a,c),1e-6),1e5).astype('f'))\n    if PROPS:val,near=PR.paint(val,near.copy(),PROPS,[eye[0]+OFF[0],eye[1]+OFF[1],eye[2]],Q,FOC*fs,pp,LAST['dist'],S,look.amb,seen,look)\n")
exec(compile(_r,'radiance_film','exec'))
def white2(rng,sd,n=512):
    a=rng.normal(size=(n,n)).astype('f')
    if sd>.3:a=cv2.GaussianBlur(a,(0,0),sd);a/=a.std()
    return a
def film(rng,look):
    """A magazine of film and its scan."""
    look.follow=rng.uniform(.4,1.);look.slip=rng.uniform(.1,.6);look.meter=rng.uniform(75,97);look.stops=rng.uniform(1,5);look.level=rng.uniform(110,225);look.curve=rng.uniform(.9,1.9);look.black=rng.uniform(0,.12)*(rng.random()<.7);look.top=rng.uniform(.86,1.);look.grain=10**rng.uniform(-2.1,-1.25);look.size=rng.uniform(0,1.1);look.halo=rng.uniform(0,.12)*(rng.random()<.6);look.wide_=rng.uniform(3,14);look.blur=rng.uniform(.5,1.3);look.vig=rng.uniform(0,.4);look.focus=rng.random()<.5;look.dust=rng.random()<.3;look.scan=rng.uniform(.5,2.5)
    look.veil=10**rng.uniform(-1.6,.2) if rng.random()<.9 else 0.
def develop_film(rng,V,N,S,look,D):
    """Exposure by hand, a film curve with toe and shoulder, halation, grain that is largest in the middle tones, focus, falling light toward the corners and the scan."""
    q=np.array([np.percentile(v[n&(yy_<.2)],look.meter) if (n&(yy_<.2)).sum()>500 else np.nan for v,n in zip(V,N)]);top=max(np.nanmax(np.r_[q,0.]),look.amb*.3,1e-4);q=np.where(np.isnan(q),top,q);q=np.maximum(q,top/2**look.stops);m=np.median(np.log(q));G=np.exp(m+look.follow*(np.log(q)-m)+np.log(2)*rng.normal(0,look.slip,len(q)));out=[];k=(255./look.level-1)**(1/look.curve)
    for v,s,g,d in zip(V,S,G,D):
        e=np.maximum(v/g,0);e[s]=np.maximum(e[s],30.)
        if look.focus and np.median(d)<6:
            f=np.clip(np.median(d),1.2,6);c=np.clip(abs(1/f-1/np.maximum(d,.5))*3.6/.107/8*3.6*.42,0,2.2);b=cv2.GaussianBlur(e,(0,0),1.6);w=np.clip(c/1.6,0,1);e=e*(1-w)+b*w
        if look.halo:e=e+look.halo*cv2.GaussianBlur(np.minimum(e,8.),(0,0),look.wide_)
        e=e*(1-look.vig*(np.hypot(_us[None],_us[:,None])/361)**2);y=1/(1+(k/np.maximum(e,1e-6))**look.curve);y=cv2.GaussianBlur(y.astype('f'),(0,0),look.blur);y=y+look.grain*np.sqrt(np.clip(y*(1-y)*4,.03,1))*white2(rng,look.size);y=look.black+(look.top-look.black)*y
        if look.dust:
            for _ in range(rng.integers(0,12)):p=rng.integers(0,512,2);cv2.line(y,tuple(map(int,p)),tuple(map(int,p+rng.integers(-9,10,2))),float(rng.choice([0.,1.])),1,cv2.LINE_AA)
        out.append(np.clip(255*y+rng.normal(0,look.scan,(512,512)),0,255).astype('uint8'))
    return out
class Mission:
    """What a crew has with it. One rover, one lander and so on look the same at every place of a block, so they tell no place from another."""
    def __init__(s,seed):s.seed=seed;r=np.random.default_rng(seed);s.style=('rover','lander','field','bare')[r.choice(4,p=[.45,.25,.12,.18])];s.suit=r.uniform(165,225);s.boot=r.uniform(.72,1.);s.tread=r.uniform(.6,.97)
    def make(s,k,rng):
        if k=='person':return PR.person(rng)
        return MADE[k](np.random.default_rng([s.seed,sum(map(ord,k))]) if k in ('lander','rover','flag','gnomon') else rng)
def stage(rng,ms,kind,middle_,spots):
    """Equipment of the new and of the old visit, and traces: (props new, props old, prints, tracks, prints of the later visit, its tracks)."""
    PR.MAKE={k:(lambda r,k=k:ms.make(k,r)) for k in MADE}
    try:
        base=PR.scenery(rng,ms.style,middle_) if ms.style!='bare' else PR.scenery(rng,'bare',middle_);clear=[p for p in base if min(np.hypot(*(p.at-c)) for c in spots)>(6.5 if p.kind=='lander' else 2.8 if p.kind=='rover' else 1.3)];stay={'same':.85,'day':.4,'any':.25}[kind];old=[]
        for p in clear:
            if rng.random()<(stay if p.kind in ('lander','field','flag') else stay*(.9 if kind=='same' else .15)):old.append(p)
        if kind!='same' and ms.style=='rover' and rng.random()<.6:old+=[p for p in PR.scenery(rng,'rover',spots[-1]) if min(np.hypot(*(p.at-c)) for c in spots)>2.8]
        new=clear+[p for p in PR.sprinkle(rng,spots[:-1]) if min(np.hypot(*(p.at-c)) for c in spots)>1.2];old=old+PR.sprinkle(rng,[spots[-1]]) if rng.random()<.6 else old
    finally:PR.MAKE=dict(MADE)
    walk=ms.style!='bare' or rng.random()<.7;W=lambda c,n:PR.walks(rng,c,n) if walk else np.zeros((0,3));T=lambda n:PR.drives(rng,spots,n) if ms.style=='rover' or rng.random()<.1 else [];every=[*spots,*[p.at for p in clear if p.kind in ('rover','lander','field')][:6]]
    return new,old,W([spots[-1],*every[:2]],rng.integers(0,5)),T(rng.integers(0,3)),W(every,rng.integers(2,9)),T(rng.integers(0,3))
def tramp(D,A8,prints,tracks,ms):
    """Traces in the 8 cm cells of the whole neighborhood."""
    if not len(prints) and not tracks:return D,A8
    D,A8=D.copy(),A8.copy();PR.press(D,A8,.08,np.zeros(2),prints if len(prints) else np.zeros((0,3)),tracks,ms.boot);return D,A8
def spot_at(o,det,F,li,prints,tracks,ms):
    """near_at() of ../revisit/visits.py with traces in the 1 cm cells."""
    D,A8,A5,_=det;ix,iy=(int(round(v/.08)) for v in o);u=np.arange(-400,401)*.08;x,y=np.meshgrid(u,-u);local=(height(x,y)+window(D,ix,iy,400)*np.clip((31-np.hypot(x,y))/5,0,1)).astype('f');v=np.arange(-FN+1,FN)*FS;x,y=np.meshgrid(v,-v);fine=cv2.remap(local,(400+x/.08).astype('f'),(400-y/.08).astype('f'),cv2.INTER_CUBIC);f,a=F;fine=(fine+f*np.clip((6.3-np.maximum(abs(x),abs(y)))/.5,0,1)).astype('f');a=a.copy()
    if len(prints) or tracks:PR.press(fine,a,FS,np.asarray(o),prints,tracks,ms.boot)
    datum=float(local[400,400]);nl=lambda X,Y:np.where(np.maximum(abs(X),abs(Y))<31.9,tr.remap(local,(400+X/.08).astype('f'),(400-Y/.08).astype('f')),height(X,Y));A=window(A8,ix,iy,400);big=cv2.remap(A,(400+x/.08).astype('f'),(400-y/.08).astype('f'),cv2.INTER_LINEAR);a=(a*(.35+.65*big)).astype('f')
    out=[(*surface(fine,FS,li,nl),a,FS,6.35,.03,0.,0.),(*surface(local,.08,li,height),A,.08,31.9,.05,0.,0.)];x,y=flatgrid(1025,.5);out.append((*surface(height(x,y),.5,li,height),window(A5,int(round(o[0]/.5)),int(round(o[1]/.5)),512),.5,255.,.08,0.,0.));return local,fine,datum,out
def ground_z(local,fine,p):return height3(None,local,fine,np.array([[p[0]]]),np.array([[p[1]]])).item()
def sweep_plan(rng,n,full):
    """Attitudes and eyes of a hand-held panorama."""
    span=360. if full else rng.uniform(150,330);step=span/(n if full else n-1);step=rng.choice([-1,1])*min(step,42.);az0=rng.uniform(0,360);phase=rng.uniform(0,6.28);tip=rng.uniform(-13,-4);P0=np.array([[az0+i*step+rng.normal(0,1.5),tip+4*np.sin(i*.42+phase)+rng.normal(0,1.),4*np.sin(i*.67+phase)+rng.normal(0,1.5)] for i in range(n)]);y=np.deg2rad(P0[:,0]);rho=rng.uniform(.2,.7);feet=np.cumsum(rng.normal(0,.03,(n,2)),0);feet-=feet.mean(0);return P0,feet+rho*np.c_[np.sin(y),np.cos(y)],feet
def papers(rng,li,n):
    """Attitudes and eyes of n documentation photographs around a target at the origin: along the shadows, across them, and from farther away."""
    P=[];E=[];eye=rng.uniform(1.35,1.7);side=rng.choice([-1,1]);want=['down','cross','cross2','far','after','far2'];want=[want[i] for i in np.sort(rng.permutation(6)[:n])] if n<=6 else want+list(rng.choice(['far','near','after'],n-6));last=None
    for k in want:
        if k in ('down','after'):d,a=11*FT*rng.uniform(.8,1.2),li[0]+180+rng.normal(0,12)
        elif k=='cross' or (k=='cross2' and last is None):d,a=7*FT*rng.uniform(.8,1.2),li[0]+90*side+rng.normal(0,15);last=(d,a)
        elif k=='cross2':d,a=last[0]+rng.normal(0,.1),last[1]+rng.choice([-1,1])*rng.uniform(6,14)
        elif k=='near':d,a=rng.uniform(1.2,2.),rng.uniform(0,360)
        else:d,a=15*FT*rng.uniform(.8,1.25),rng.uniform(0,360)
        t=np.deg2rad(a);e=-d*np.array([np.sin(t),np.cos(t)]);p=-np.rad2deg(np.arctan2(eye,d))+rng.normal(0,4)
        if k in ('far','far2'):p=rng.uniform(-14,-3);a=a+rng.normal(0,15)          # the horizon or the vehicle is in view
        P.append((a+rng.normal(0,3),p,rng.normal(0,4)));E.append(e)
    return np.array(P),np.array(E),eye
def pictures(rng,look,P0,eyes,feet,near,o,li,far,props,table_=None):
    """Radiance of the photographs taken around one spot. eyes: east, north and height above ground."""
    global OFF,PROPS,table
    local,fine,datum,lev=near;lev=lev+[(*f,-o[0],-o[1]) for f in far];OFF=np.asarray(o,float);PROPS=props;fs=look.fs;pp=look.pp;R=[];D=[];Y=[];C=np.stack([tr.rotation(*p) for p in P0]);see=None
    for i,Q in enumerate(C):
        z=ground_z(local,fine,eyes[i]);e=np.array([eyes[i,0],eyes[i,1],z+eyes[i,2]]);see=reach(e,li) if see is None or i%4==0 else see;look.man=True;table=table_ or slow;R.append(radiance(Q,e,P0[i,0],fs,pp,local,fine,datum,lev,look,[],feet[i],see));D.append(LAST['dist'])
        g=LAST['ground'][:,18+5*np.arange(96)];Y.append(np.where(g.all(0),-1.,np.where(g.any(0),g.argmax(0),512.)))          # -1: the ground reaches the upper border
    PROPS=[];table=slow;return R,D,C,np.array(Y),see
def begin(j,seed,ms_seed):
    global MID,SX,SY
    rng=start(j,seed);ms=Mission(ms_seed);r,t=float(os.environ.get('RMAX','20'))*rng.random(),rng.uniform(0,2*np.pi);c=np.array([r*np.sin(t),r*np.cos(t)]);return rng,ms,c
def settle(props,D):
    """Puts the solids on the ground of the station."""
    for p in props:
        z=float(height(np.array([[p.at[0]]]),np.array([[p.at[1]]]))[0,0]);i,k=int(round(800-p.at[1]/.08)),int(round(800+p.at[0]/.08));p.z=z+(float(D[i-2:i+3,k-2:k+3].mean()) if 2<=i<1599 and 2<=k<1599 and np.hypot(*p.at)<60 else 0.)-.02
def visit(j,lite_):
    """Renders both visits. The old panorama stands in the middle, the new photographs lie around c."""
    global MID,SX,SY
    rng,ms,c=begin(j,(990000+100000*RUN) if lite_ else 970000,940000+REG+1000*(RUN if lite_ else 0));pan=(rng.random()<.35) if lite_ else MODE=='panorama';ns=1 if pan else int(rng.integers(2,5)) if not lite_ else 3;cell=lambda p:np.round(np.asarray(p)/.08)*.08
    spots=[cell(c)] if pan else [cell(c+(rng.normal(0,3.5,2) if i else 0)) for i in range(ns)];spots.append(np.zeros(2));SX,SY=S[j];MID=GR.middle(LV,S[j],rng,PAR,feet=np.array(spots));suns,kind,seen=clock(rng);det=details(rng,np.array(spots));new,old,w0,t0,w1,t1=stage(rng,ms,kind,c,spots);settle(new+old,det[0]);first=rng.random()<.5;seed=int(rng.integers(1<<31));res=[]
    A=(w0,t0);B=(np.concatenate([w0,w1]),t0+t1);both=[B,A] if first or kind!='same' else [A,B]          # the later visit finds more traces
    for v,li in enumerate(suns):
        SX,SY=S[j];q=np.random.default_rng(seed);size=401 if lite_ else 1601;far=[] if lite_ else far_light(q,li)
        if lite_:
            for m,st in ((401,4.),(401,20.),(401,120.)):x,y=flatgrid(m,st);far.append([*surface(height(x,y),st,li,height),albedo(q,m,[(12,.08),(m,.06)]),st,(m-1)/2*st-st,.1])
        pr,tk=both[v];D8,A8=tramp(det[0],det[1],pr,tk,ms);dt=(D8,A8,det[2],det[3]);look=Look(rng,li);more(rng,look);dress(rng,look);look.body=profile(BODY*[look.wide,look.tall/1.85],600);film(rng,look);look.fs=1+rng.normal(0,.01);look.pp=rng.normal(0,4,2);R=[];DD=[];CC=[];YY=[];PL=[];SP=[];EY=[];sees=[]
        for s,o in enumerate([spots[-1]] if v else spots[:-1]):
            F=det[3](2*FN-1,[[0.,0.]]) if not (v==1 and s==0 and False) else None;SX,SY=S[j]+o;near=spot_at(o,dt,F,li,pr,tk,ms)
            if v or pan:n=8 if lite_ else int(rng.integers(8,21));full=True if lite_ else rng.random()<.7;P0,E,feet=sweep_plan(rng,n,full);H=rng.uniform(1.35,1.7);eyes=np.c_[E,H+rng.normal(0,.03,n)];ta=circle(near[0],near[1],np.array([0.,0.,ground_z(near[0],near[1],[0,0])+H])) if lite_ else None;eyes=np.c_[np.zeros((n,2)),np.full(n,H)] if lite_ else eyes
            else:n=(3,3,2)[s] if lite_ else int(rng.integers(3,8));P0,E,H=papers(rng,li,n);eyes=np.c_[E,H+rng.normal(0,.05,n)];t=np.deg2rad(P0[:,0]);feet=E-rng.uniform(.2,.5)*np.c_[np.sin(t),np.cos(t)];ta=None
            r,d,C,Y,see=pictures(rng,look,P0,eyes,feet,near,o,li,far,old if v else new,ta);R+=r;DD+=d;CC.append(C);YY.append(Y);PL.append(eyes[:,:2]+o);SP+=[s]*n;EY.append(eyes[:,2]);sees.append(see)
        I=develop_film(rng,*zip(*R),look,DD);res.append(dict(I=I,C=np.concatenate(CC),true=np.concatenate(YY),place=np.concatenate(PL),spot=np.array(SP),eye=np.concatenate(EY),sun=np.asarray(li),seen=float(np.mean(sees)),fs=look.fs,pp=look.pp,full=bool(v or pan) and full))
    return res,kind,c,spots,pan,ms
def place(j):
    t0=time.time();(q,r),kind,c,spots,pan,ms=visit(j,False)
    for d,x in (('query',q),('map',r)):
        for i,im in enumerate(x['I']):cv2.imwrite(str(OUT/d/f'frames/{REG}_{j}_{i}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,93])
    yaw=lambda C:np.rad2deg(np.arctan2(C[:,0,2],C[:,2,2]))%360;common=lambda x:dict(C=x['C'],yaw=yaw(x['C']),sun=x['sun'],seen=x['seen'],fs=x['fs'],pp=x['pp'],place=x['place'],spot=x['spot'],eye_height=x['eye'],true=x['true'],kind=kind,style=ms.style,full=x['full'],high=TOLD)
    np.savez_compressed(OUT/f'map/ref{REG}_{j}.npz',off=np.zeros(2),**common(r));n=len(q['I']);E,F=zip(*[observe(im,True) for im in q['I']]);o=common(q);o['distance']=np.hypot(*c)
    if pan:P=pairs(list(F));N,s=offset.links(n,*P);k=offset.solve(n,*P);np.savez_compressed(OUT/f'query/obs{REG}_{j}.npz',edge=E,L=P[0],N=N,R=s['R'],e=s['e'],g=s['g'],sd=s['sd'],rel=s['rel'],group=s['group'],M=P[1],R_all=k['R'],e_all=k['e'],g_all=k['g'],group_all=k['group'],**o)
    else:e=np.repeat(np.eye(3)[None],n,0);g=np.arange(n);np.savez_compressed(OUT/f'query/obs{REG}_{j}.npz',edge=E,R=e,R_all=e,R_clean=e,group=g,group_all=g,group_clean=g,**o)
    return j,kind,ms.style,'%.0f m'%np.hypot(*c),(n,len(r['I'])),'Sun',np.round(q['sun'],1).tolist(),'without sky %d'%(q['true']<0).all(1).sum(),round(time.time()-t0,1)
def lite(j):
    t0=time.time();(q,r),kind,c,spots,pan,ms=visit(j,True);o=dict(off=c,sun=np.array([q['sun'],r['sun']]),kind=kind,pan=pan,style=ms.style,place=S[j],spot=q['spot'])
    for v,x in enumerate((q,r)):cv2.imwrite(str(OUT/f'{RUN}_{REG}_{j}_{v}.jpg'),np.hstack(x['I']),[cv2.IMWRITE_JPEG_QUALITY,92]);o.update({f'C{v}':x['C'],f'true{v}':x['true'],f'place{v}':x['place'],f'see{v}':x['seen']})
    np.savez_compressed(OUT/f'{RUN}_{REG}_{j}.npz',**o);return j,kind,ms.style,'%.0f m'%np.hypot(*c),round(time.time()-t0,1)
if __name__=='__main__':
    LITE,RUN=(int(os.environ.get(k,'0')) for k in ('LITE','RUN'));MODE=os.environ.get('MODE','documents');OUT=Path(_G[0]).resolve();[(OUT/a).mkdir(parents=True,exist_ok=True) for a in (['.'] if LITE else ('query/frames','map/frames'))]
    for name in _G[1:]:
        REG=int(name);b=GR.BLOCKS[name];t0=time.time();J=json.loads((GR.TERR/f'block{name}.json').read_text());LV=[(np.array(l[0]),*l[1:]) for l in GR.levels(name,'truth')];S=np.array(J['stations']);PAR=J['par'];POLAR=b['kind']=='polar';MID=None;SX=SY=0.
        if POLAR:CEN=np.array(PAR['center'])
        else:LAT=np.deg2rad(b['center'][1]);RR=RR[RR<33000];REACH=33000.
        if LITE:RR=np.r_[np.arange(.45,6.6,.015),np.arange(6.6,32,.06),np.arange(32,256,1.),np.arange(256,1500,8.),np.geomspace(1500,min(REACH,60000.),160)];S=np.random.default_rng(980000+REG+1000*RUN).uniform(-6000,6000,(20*LITE,2));_h=GR.at(LV,S[:,:1]+np.array([[30,-30,0,0.]]),S[:,1:]+np.array([[0,0,30,-30.]]));S=S[np.hypot(_h[:,0]-_h[:,1],_h[:,2]-_h[:,3])/60<np.tan(np.deg2rad(18))][:LITE]
        else:[np.savez(OUT/f'{a}/sites{REG}.npz',sites=S,hollow=J['hollow']) for a in ('query','map')]
        with Pool(int(os.environ.get('P','11'))) as pool:
            for r in pool.imap_unordered(lite if LITE else place,range(len(S)),chunksize=1):print('  ',*r,flush=True) if not LITE or r[0]%14==0 else None
        print(REG,'done',round(time.time()-t0,1),'s',flush=True)
