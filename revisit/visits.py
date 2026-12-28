"""Two visits to the same ground. Run from the original dense/ tools after ground.py.   python visits.py OUTDIR BLOCK...
At every station a mapping rover takes a full panorama of 8 to 12 photographs, and another visit takes 8 to 12 photographs up to 20 m away (uniform in distance), a full turn in 70% of the cases. Both see the same craters, rocks and albedo under the Sun of their own hour. The later Sun is that of the same hours (within 1.5 degrees), of a neighboring day, or of any hour, one third each.
query/obs{block}_{station}.npz has the format of ../hidden_ground/rover.py. map/ref{block}_{station}.npz holds position, attitude and Sun of the mapping panorama. Light, film and cameras are those of ../south_pole/polar.py."""
import sys,os
from pathlib import Path
VIS=Path(__file__).resolve().parent;_V=sys.argv[1:];HG=Path(os.environ.get('HG',VIS.parent/'hidden_ground')).resolve();sys.argv=sys.argv[:1];__file__=str(VIS/'rover.py');os.environ.setdefault('POLE',str(HG.parent/'south_pole'))
exec(compile((HG/'rover.py').read_text().split("\nif __name__=='__main__' and _B:")[0],'rover','exec'))
def spread(z,st,rng,rocks,craters,dmin,dmax,feet,clear):
    """features() of ../camera_offset/scene.py with free ground around several places (cells from the middle)."""
    n=len(z);mid=n//2;area=(n*st)**2;Y,X=np.ogrid[:n,:n];F=np.atleast_2d(feet)
    for k,rock in [(craters,False),(rocks,True)]:
        lo,hi=dmin*(2 if not rock else 1),dmax*(4 if not rock else 1)
        for _ in range(rng.poisson(k*(lo**-2-hi**-2)*area)):
            D=(lo**-2-rng.uniform()*(lo**-2-hi**-2))**-.5;w=D/2/st;i,j=rng.uniform(0,n,2);p=rng.uniform(size=2)
            if np.hypot((j-mid)*st-F[:,0],(mid-i)*st-F[:,1]).min()<clear+D:continue
            c=int(2*w+2);a=slice(max(0,int(i)-c),min(n,int(i)+c+1));b=slice(max(0,int(j)-c),min(n,int(j)+c+1));d=np.hypot((X[:,b]-j)*(.75+.6*p[0]),Y[a]-i)/w
            if rock:dz=D*(.25+.3*p[1])*np.sqrt(np.maximum(0,1-d*d))
            else:dz=D*(.03+.14*p[1])*(.25*np.exp(-((d-1.05)/.2)**2)-np.maximum(0,1-d*d))
            z[a,b]+=dz.astype('f')
def details(rng,feet):
    """Relief and albedo below the 0.5 m cells for 64 m around the station: 8 cm cells, and 1 cm cells for 13 m."""
    k=.0035*10**rng.uniform(-.5,.5);c=.04*10**rng.uniform(-.3,.3);n=1601;D=.055*white(rng,32,n)+.019*white(rng,134,n)+.006*white(rng,660,n)+.004*white(rng,n,n);spread(D,.08,rng,k,c,.16,1.2,feet,1.);A8=albedo(rng,n,[(48,.13),(240,.15),(1260,.13),(1601,.08)]);A5=albedo(rng,1153,[(22,.1),(225,.08),(1153,.1)])
    def fine(m,feet):
        F=np.zeros((m,m),'f')
        for L in (.32,.16,.08,.04):F+=np.tan(np.deg2rad(8))*L/(2*np.pi)*1.4*white(rng,int(m*FS/L*2),m)
        spread(F,FS,rng,k,c,.03,.25,feet,.5);a=np.ones((m,m),'f')
        for L in (.64,.32,.16,.08,.04):a+=.06*white(rng,int(m*FS/L*2),m)
        return F,a.clip(.4,1.7)
    return D,A8,A5,fine
def window(Z,cx,cy,h):n=len(Z)//2;return Z[n-cy-h:n-cy+h+1,n+cx-h:n+cx+h+1]
def near_at(off,det,F,li):
    """Ground and light within 256 m of a camera place at off (m) from the station. SX, SY is that place."""
    D,A8,A5,_=det;ix,iy=(int(round(v/.08)) for v in off);u=np.arange(-400,401)*.08;x,y=np.meshgrid(u,-u);local=(height(x,y)+window(D,ix,iy,400)*np.clip((31-np.hypot(x,y))/5,0,1)).astype('f');v=np.arange(-FN+1,FN)*FS;x,y=np.meshgrid(v,-v);fine=cv2.remap(local,(400+x/.08).astype('f'),(400-y/.08).astype('f'),cv2.INTER_CUBIC);f,a=F;fx,fy=(0,0) if len(f)==2*FN-1 else [int(round(v/FS)) for v in off];fine=(fine+window(f,fx,fy,FN-1)*np.clip((6.3-np.maximum(abs(x),abs(y)))/.5,0,1)).astype('f');a=window(a,fx,fy,FN-1);datum=float(local[400,400]);nl=lambda X,Y:np.where(np.maximum(abs(X),abs(Y))<31.9,tr.remap(local,(400+X/.08).astype('f'),(400-Y/.08).astype('f')),height(X,Y))
    out=[(*surface(fine,FS,li,nl),a,FS,6.35,.03,0.,0.),(*surface(local,.08,li,height),window(A8,ix,iy,400),.08,31.9,.05,0.,0.)];x,y=flatgrid(1025,.5);out.append((*surface(height(x,y),.5,li,height),window(A5,int(round(off[0]/.5)),int(round(off[1]/.5)),512),.5,255.,.08,0.,0.));return local,fine,datum,out
def clock(rng):
    """Two Suns of the same place. Returns both directions, the class of the second and whether each reaches the station."""
    kind=os.environ.get('KIND') or ('same','day','any')[rng.integers(3)];see=lambda li:reach(np.array([0,0,float(height(np.zeros((1,1)),np.zeros((1,1)))[0,0])+1.]),li)
    if POLAR:
        P=CEN+[SX,SY];rho=np.hypot(*P);lat=-(np.pi/2-2*np.arctan(rho/2/Rm));lon=np.arctan2(*P)
        def at(H,dec):s=np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(H);A=np.arctan2(-np.sin(H)*np.cos(dec),np.cos(lat)*np.sin(dec)-np.sin(lat)*np.cos(dec)*np.cos(H));return np.array([np.rad2deg(A+lon)%360,np.rad2deg(np.arcsin(s))])
        def any_():
            want=rng.random()<2/3
            for i in range(3000):
                H,dec=rng.uniform(-np.pi,np.pi),np.deg2rad(1.54*np.sin(rng.uniform(0,2*np.pi)));li=at(H,dec)
                if li[1]>.2 and (i>2900 or (see(li)>.5)==want):return H,dec,li
        H,dec,a=any_()
        for _ in range(200):
            b=any_()[2] if kind=='any' else at(H+np.deg2rad(rng.uniform(-1.5,1.5) if kind=='same' else rng.choice([-1,1])*rng.uniform(6,24)),dec)
            if b[1]>.2:break
        else:b=a.copy()
    else:
        def at(el,dec,side):e=np.deg2rad(el);c=np.rad2deg(np.arccos(np.clip((np.sin(dec)-np.sin(LAT)*np.sin(e))/(np.cos(LAT)*np.cos(e)),-1,1)));return np.array([c if side else 360-c,el])
        el=lambda:rng.uniform(4,15) if rng.random()<.5 else rng.uniform(15,45)
        e,dec,side=el(),np.deg2rad(rng.uniform(-1.5,1.5)),rng.random()<.5;a=at(e,dec,side)
        if kind=='same':b=at(np.clip(e+rng.uniform(-1.5,1.5),3,46),dec,side)
        elif kind=='day':e2=e+rng.choice([-1,1])*rng.uniform(6,24);e2=e2 if 4<=e2<=46 else 2*e-e2;b=at(np.clip(e2,4,46),dec,side)
        else:b=at(el(),np.deg2rad(rng.uniform(-1.5,1.5)),rng.random()<.5)
    return (a,b),kind,(see(a),see(b))
def place(j):
    global MID,SX,SY,table
    t0=time.time();rng=start(j,870000);r,t=float(os.environ.get('RMAX','20'))*rng.random(),rng.uniform(0,2*np.pi);off=np.round(np.array([r*np.sin(t),r*np.cos(t)])/.08)*.08;feet=np.array([[0.,0.],off]);MID=GR.middle(LV,S[j],rng,PAR,feet=feet);suns,kind,seen=clock(rng);H=rng.uniform(1.,1.8);det=details(rng,feet);share=np.abs(off).max()<6.5;F0=det[3](2601,feet) if share else None;seed=int(rng.integers(1<<31));out=[]
    for v,(li,o) in enumerate(zip(suns,feet)):
        SX,SY=S[j];far=far_light(np.random.default_rng(seed),li);SX,SY=S[j]+o;local,fine,datum,lev=near_at(o,det,F0 or det[3](2*FN-1,[[0.,0.]]),li);lev=lev+[(*f,-o[0],-o[1]) for f in far];look=Look(rng,li);more(rng,look);dress(rng,look);look.man=False
        n=int(rng.choice([8,9,10,12]));full=v==1 or rng.random()<.7;span=360. if full else rng.uniform(170,330);step=rng.choice([-1,1])*span/(n if full else n-1);step=np.sign(step)*min(abs(step),40.);az0=rng.uniform(0,360);lean=rng.normal(0,3,2)
        P0=np.array([[az0+i*step+rng.normal(0,.9),-9+lean[0]*np.cos(np.deg2rad(i*step))+rng.normal(0,.7),lean[1]*np.sin(np.deg2rad(i*step))+rng.normal(0,1)] for i in range(n)]);C=np.stack([tr.rotation(*p) for p in P0]);rho=0. if v else rng.uniform(0,.3);fs=1+rng.normal(0,.01);pp=rng.normal(0,4,2);g0=height3(None,local,fine,np.array([[0.]]),np.array([[0.]])).item();eyes=np.c_[rho*np.sin(np.deg2rad(P0[:,0])),rho*np.cos(np.deg2rad(P0[:,0])),np.full(n,g0+H)];see=reach(eyes[0],li);table=circle(local,fine,eyes[0]) if v else slow
        I=develop(rng,*zip(*[radiance(Q,eyes[i],P0[i,0],fs,pp,local,fine,datum,lev,look,[],np.zeros(2),see) for i,Q in enumerate(C)]),look);d=OUT/('map' if v else 'query')
        for i,im in enumerate(I):cv2.imwrite(str(d/f'frames/{REG}_{j}_{i}.jpg'),im,[cv2.IMWRITE_JPEG_QUALITY,93])
        if v:np.savez_compressed(d/f'ref{REG}_{j}.npz',C=C,yaw=P0[:,0],sun=li,seen=see,off=o,high=H,fs=fs,pp=pp,kind=kind)
        else:
            E,F=zip(*[observe(im,True) for im in I]);P=pairs(list(F));N,s=offset.links(n,*P);q=offset.solve(n,*P);np.savez_compressed(d/f'obs{REG}_{j}.npz',C=C,edge=E,L=P[0],N=N,R=s['R'],e=s['e'],g=s['g'],sd=s['sd'],rel=s['rel'],group=s['group'],sun=li,seen=see,eye=eyes,datum=datum,rho=rho,side=0.,fs=fs,pp=pp,M=P[1],R_all=q['R'],e_all=q['e'],g_all=q['g'],group_all=q['group'],yaw=P0[:,0],lander=False,full=full,high=H,place=np.zeros((n,2)),kind=kind)
        out.append((n,round(float(li[0])),round(float(li[1]),1),round(float(see),2)))
    return j,kind,'%.0f m'%np.hypot(*off),*out,round(time.time()-t0,1)
slow=table
def circle(local,fine,eye):
    """table() of ../camera_offset/scene.py for all directions at once."""
    lev=np.deg2rad(np.arange(-66,38,EL));A_=np.deg2rad(np.arange(int(360/AZ))*AZ);out=[]
    for a in np.array_split(A_[:,None],48):h=height3(None,local,fine,np.sin(a)*RR+eye[0],np.cos(a)*RR+eye[1]);s=np.arctan2((tr.R+h)*np.cos(RR/tr.R)-tr.R-eye[2],(tr.R+h)*np.sin(RR/tr.R));e=np.maximum.accumulate(s,axis=1);idx=np.stack([np.searchsorted(row,lev) for row in e]);k=idx.clip(1,len(RR)-1);i=np.arange(len(k))[:,None];l=s[i,k-1];u=s[i,k];t=((lev-l)/np.maximum(u-l,1e-10)).clip(0,1);out.append(np.where(idx<len(RR),RR[k-1]+t*(RR[k]-RR[k-1]),0))
    T=np.concatenate(out).astype('f');return lambda z,l,f,e,yaw:T[(int(round((yaw-38)/AZ))+np.arange(int(76/AZ)))%len(T)]
def lite(j):
    """Training pair for ground.py's network: eight photographs per visit, no skylines or links."""
    global MID,SX,SY,table
    t0=time.time();rng=start(j,880000+100000*RUN);r,t=20*rng.random(),rng.uniform(0,2*np.pi);off=np.round(np.array([r*np.sin(t),r*np.cos(t)])/.08)*.08;feet=np.array([[0.,0.],off]);MID=GR.middle(LV,S[j],rng,PAR,feet=feet);suns,kind,seen=clock(rng);H=rng.uniform(.9,1.9);det=details(rng,feet);F0=det[3](2601,feet) if np.abs(off).max()<6.5 else None;seed=int(rng.integers(1<<31));_g=np.arange(-20,21)*2.5;_x,_y=np.meshgrid(_g,-_g);o_=dict(off=off,sun=np.array(suns),high=H,kind=kind,map=GR.at(MP,_x+S[j,0],_y+S[j,1]).astype('f'),place=S[j]);a0=rng.uniform(0,360)
    for v,(li,o) in enumerate(zip(suns,feet)):
        SX,SY=S[j];r_=np.random.default_rng(seed);far=[]
        for m,st in ((401,4.),(401,20.),(401,120.)):x,y=flatgrid(m,st);far.append([*surface(height(x,y),st,li,height),albedo(r_,m,[(12,.08),(m,.06)]),st,(m-1)/2*st-st,.1])
        SX,SY=S[j]+o;local,fine,datum,lev=near_at(o,det,F0 or det[3](2*FN-1,[[0.,0.]]),li);lev=lev+[(*f,-o[0],-o[1]) for f in far];look=Look(rng,li);more(rng,look);dress(rng,look);look.man=False;az0=rng.uniform(0,360);lean=rng.normal(0,3,2);tip=rng.uniform(-16,-7)
        P0=np.array([[az0+i*45,tip+lean[0]*np.cos(i*.785)+rng.normal(0,.7),lean[1]*np.sin(i*.785)+rng.normal(0,1)] for i in range(8)]);C=np.stack([tr.rotation(*p) for p in P0]);fs=1+rng.normal(0,.01);pp=rng.normal(0,4,2);g0=height3(None,local,fine,np.array([[0.]]),np.array([[0.]])).item();e=np.array([0.,0.,g0+H]);see=reach(e,li);table=circle(local,fine,e)
        I=develop(rng,*zip(*[radiance(Q,e,P0[i,0],fs,pp,local,fine,datum,lev,look,[],np.zeros(2),see) for i,Q in enumerate(C)]),look);cv2.imwrite(str(OUT/f'{RUN}_{REG}_{j}_{v}.jpg'),np.hstack(I),[cv2.IMWRITE_JPEG_QUALITY,92]);o_.update({f'C{v}':C,f'fs{v}':fs,f'pp{v}':pp,f'see{v}':see})
    np.savez(OUT/f'{RUN}_{REG}_{j}.npz',**o_);return j,kind,'%.0f m'%np.hypot(*off),round(time.time()-t0,1)
if __name__=='__main__':
    LITE,RUN=(int(os.environ.get(k,'0')) for k in ('LITE','RUN'));OUT=Path(_V[0]).resolve();[(OUT/a).mkdir(parents=True,exist_ok=True) for a in (['.'] if LITE else ('query/frames','map/frames'))]
    for name in _V[1:]:
        REG=int(name);b=GR.BLOCKS[name];t0=time.time();J=json.loads((GR.TERR/f'block{name}.json').read_text());LV=[(np.array(l[0]),*l[1:]) for l in GR.levels(name,'truth')];MP=[(np.array(l[0]),*l[1:]) for l in GR.levels(name,'map')[:1]] if LITE else None;S=np.array(J['stations']);PAR=J['par'];POLAR=b['kind']=='polar';MID=None;SX=SY=0.
        if POLAR:CEN=np.array(PAR['center'])
        else:LAT=np.deg2rad(b['center'][1]);RR=RR[RR<33000];REACH=33000.
        if LITE:RR=np.r_[np.arange(.45,6.6,.015),np.arange(6.6,32,.06),np.arange(32,256,1.),np.arange(256,1500,8.),np.geomspace(1500,min(REACH,60000.),160)];S=np.random.default_rng(890000+REG+1000*RUN).uniform(-6000,6000,(20*LITE,2));_h=GR.at(LV,S[:,:1]+np.array([[30,-30,0,0.]]),S[:,1:]+np.array([[0,0,30,-30.]]));S=S[np.hypot(_h[:,0]-_h[:,1],_h[:,2]-_h[:,3])/60<np.tan(np.deg2rad(18))][:LITE]
        else:[np.savez(OUT/f'{a}/sites{REG}.npz',sites=S,hollow=J['hollow']) for a in ('query','map')]
        with Pool(int(os.environ.get('P','11'))) as pool:
            for r in pool.imap_unordered(lite if LITE else place,range(len(S)),chunksize=1):print('  ',*r,flush=True) if not LITE or r[0]%20==0 else None
        print(REG,'done',round(time.time()-t0,1),'s',flush=True)
