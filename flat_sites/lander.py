"""The same frames with a lander and small equipment in view, as in the panoramas of a landing site. Run from dense/ with the environment of scene.py.
   python lander.py DATADIR REGION...      reads frames and obs files of scene.py and writes gear{region}_{site}.npz with the same fields
Shapes and distances are drawn at random from round numbers: a body 7 m high and 4 to 9 m wide at 12 to 60 m, two to six poles, boxes and a standing figure at 5 to 40 m."""
import sys,os,json,time
from pathlib import Path
STUDY=Path(__file__).resolve().parent;ARGS=sys.argv[1:];src=(STUDY/'scene.py').read_text().split("if __name__=='__main__':")[0].replace("STUDY=Path(__file__).resolve().parent","STUDY=Path(STUDY)");exec(compile(src,'flat-scene','exec'))
def solids(rng):
    """Outlines as polygons in a vertical plane that faces the camera: bearing, distance, points (across, up) in meters and gray levels."""
    out=[];b=rng.uniform(0,360);d=12+48*rng.random()**1.3;w=rng.uniform(4,9)/2;q=lambda a:a*rng.uniform(.85,1.15)
    out.append((b,d,np.array([[-q(w),1.2],[-q(w),3.1],[-q(w*.55),3.3],[-q(w*.6),5.4],[-q(w*.3),7],[q(w*.3),7],[q(w*.6),5.6],[q(w*.55),3.3],[q(w),3.1],[q(w),1.2]]),rng.uniform(60,235)))
    for s in (-1,1):out.append((b,d,np.array([[s*w*.8,1.4],[s*w*1.3,0],[s*w*1.36,0],[s*w*.92,1.6]]),rng.uniform(80,220)))
    for _ in range(rng.integers(2,7)):
        a,r=(b+rng.normal(0,70))%360,rng.uniform(5,40);k=rng.integers(3)
        if k==0:h=rng.uniform(1.2,2.3);o=np.array([[-.02,0],[-.02,h],[.02,h],[.02,0]])+0.;out.append((a,r,o,rng.uniform(120,240)));out.append((a,r,np.array([[0,h-.7],[0,h],[1.,h-.02],[1.,h-.7]]),rng.uniform(90,220))) if rng.random()<.5 else None
        elif k==1:h,l=rng.uniform(.3,1.2),rng.uniform(.3,1.2);out.append((a,r,np.array([[-l/2,0],[-l/2,h],[l/2,h],[l/2,0]]),rng.uniform(70,235)))
        else:out.append((a,r,np.array([[-.25,0],[-.42,.9],[-.38,1.5],[-.16,1.85],[.16,1.85],[.38,1.5],[.42,.9],[.25,0]]),rng.uniform(150,245)))
    return sorted((o for o in out if o),key=lambda o:-o[1])
def one(a):
    reg,j=a;t0=time.time();d=dict(np.load(OUT/f'obs{reg}_{j}.npz'));C,eye=d['C'],d['eye'];n=len(C);rng=np.random.default_rng(580000+100*reg+j);O=solids(rng);E=[];F=[];ground0=float(d['datum']);tex=np.random.default_rng(j).normal(0,1,(64,64)).astype('f')
    for i in range(n):
        im=cv2.imread(str(OUT/f'frames/{reg}_{j}_{i}.jpg'),0).astype('f')
        for b,r,p,g in O:
            b0=np.deg2rad(b);ctr=np.array([r*np.sin(b0),r*np.cos(b0)]);ax=np.array([np.cos(b0),-np.sin(b0)]);W=np.c_[ctr[0]+p[:,0]*ax[0]-eye[i,0],ground0+p[:,1]-eye[i,2],ctr[1]+p[:,0]*ax[1]-eye[i,1]]@C[i]
            if (W[:,2]<.5).any():continue
            f=FOC*float(d['fs']);u=np.c_[W[:,0]/W[:,2]*f+255.5+d['pp'][0],-W[:,1]/W[:,2]*f+255.5-d['pp'][1]]
            if u[:,0].max()<0 or u[:,0].min()>511:continue
            m=np.zeros((512,512),'uint8');cv2.fillPoly(m,[np.rint(u*16).astype('i4')],255,cv2.LINE_AA,4);m=m.astype('f')/255;yy,xx=np.nonzero(m>0);T=g+22*tex[(yy//7)%64,(xx//7)%64];im[yy,xx]=im[yy,xx]*(1-m[yy,xx])+T*m[yy,xx]
        e,f=observe(np.clip(im,0,255).astype('uint8'),True);E.append(e);F.append(f)
        if os.environ.get('PREVIEW'):cv2.imwrite(str(OUT/f'frames/gear_{reg}_{j}_{i}.jpg'),im)
    P=pairs(F);N,s=offset.links(n,*P);q=offset.solve(n,*P);d.update(edge=np.array(E),L=P[0],N=N,R=s['R'],e=s['e'],g=s['g'],sd=s['sd'],rel=s['rel'],group=s['group'],M=P[1],R_all=q['R'],e_all=q['e'],g_all=q['g'],group_all=q['group'],lander=[next(o[0] for o in O if len(o[2])==10),next(o[1] for o in O if len(o[2])==10)]);np.savez_compressed(OUT/f'gear{reg}_{j}.npz',**d);return reg,j,round(time.time()-t0,1)
if __name__=='__main__':
    OUT=Path(ARGS[0]).resolve();J=[(int(r),j) for r in ARGS[1:] for j in range(NS) if (OUT/f'obs{r}_{j}.npz').exists()]
    with Pool(int(os.environ.get('P','20'))) as p:
        for r in p.imap_unordered(one,J):print(r,flush=True)
    print('gear done',len(J))
