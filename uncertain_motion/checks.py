"""Known answers, limits, agreement with an independent integral and controlled faults. No Apollo, no test terrain."""
import model
from controls import *
sys.path.append(str(REPO/'trajectory'))
rng=np.random.default_rng(1)
_E=ct.CDLL(str(HERE/'ev.so'));_E.eval.argtypes=[ct.c_int]*2+[ct.c_void_p]*4;_E.eval.restype=None
def view_scores(q,h,R):
    R=np.ascontiguousarray(R,'d');h=np.ascontiguousarray(h,'d');o=np.empty(len(R));_E.eval(len(q),len(R),ptr(q),ptr(h),ptr(R),ptr(o));return o
def ideal(h,R,f=FOCAL):
    # skyline drawn from the candidate map itself at a known orientation
    u=18+5*np.arange(96)-255.5;yy=np.empty(96)
    for c,x in enumerate(u):
        v=np.arange(-255,256,.05);q=np.stack([np.full_like(v,x),v,np.full_like(v,f)],1)@R.T
        e=np.rad2deg(np.arctan2(q[:,1],np.hypot(q[:,0],q[:,2])));a=np.rad2deg(np.arctan2(q[:,0],q[:,2]))*10
        d=e-np.interp(a,np.arange(3600),h,period=3600);k=np.flatnonzero((d[:-1]<0)&(d[1:]>=0));yy[c]=255.5-(v[k[-1]] if len(k) else np.nan)
    return np.stack([np.nan_to_num(yy,nan=0.),np.isfinite(yy)*1.],1)
def corrupt(U,k,B,n):
    # Insert rotation B into the single link between usable views k-1 and k.
    U=U.copy();at=lambda i,j:np.eye(3) if i==j else U0[0,j*(j-1)//2+i];U0=U.copy()
    for j in range(k,n):
        for i in range(k):U[0,j*(j-1)//2+i]=at(i,k-1)@at(k-1,k)@B@at(k,j)
    return U
if __name__=='__main__':
    # 1 conventions
    for p in rng.uniform([0,-30,-20],[360,10,20],(50,3)):
        R=rotation(p);f=R[:,2];assert np.allclose([np.rad2deg(np.arctan2(f[0],f[2]))%360,np.rad2deg(np.arcsin(f[1])),np.rad2deg(np.arctan2(R[1,0],R[1,1]))],p)
    bank,rows=simulated(101,0);s=3
    C=np.stack([rotation([40+15*i,-9+3*np.sin(i),4*np.cos(i)]) for i in range(24)]);keys=np.arange(0,24,4)
    edge=np.stack([ideal(bank[s],C[k]) for k in keys]);r=dict(edge=edge,f=np.full(6,FOCAL),V=np.ones(6,bool),keys=keys,C=C,G=C,L=np.zeros((0,13)),station=s)
    pr,f=scores(bank,r);err=[]
    for i in range(6):
        k=np.unravel_index(f[i,s].argmax(),f[i,s].shape);t=C[keys[i]][:,2];err.append(abs((k[0]*.5-np.rad2deg(np.arctan2(t[0],t[2]))+180)%360-180))
        assert err[-1]<=.51
    print('ideal skylines: heading of the best cell at the true station within %.2f deg'%max(err))
    # 2 exact links, no faults, no slack: compare with brute force integration over the first orientation
    b=.25;n=3;V=np.arange(6)<n;q=dict(r,V=V);g=dict(N=2880,np_=13,nr=13,dp=.05,dr=.1);h=bank[[s]]
    tilt=model.TILT.copy();P,F=scores(h,q,g);z=evidence(P,emission(P,F,b,(0,0,0),g),1e-300,motion(q,'perfect'),g)[0]
    c0=np.array([np.rad2deg(np.arctan2(C[0][0,2],C[0][2,2])),np.rad2deg(np.arcsin(C[0][1,2])),np.rad2deg(np.arctan2(C[0][1,0],C[0][1,1]))])
    st=np.array([.04,.02,.04]);G=np.stack(np.meshgrid(*[np.arange(-30,31)*a for a in st],indexing='ij'),-1).reshape(-1,3)+c0;R0=np.stack([rotation(p) for p in G])
    lp=-.5*((G[:,1]-tilt[0])/tilt[1])**2-.5*((G[:,2]-tilt[2])/tilt[3])**2-np.log(360*2*np.pi*tilt[1]*tilt[3])
    for i in range(n):lp=lp+b*(view_scores(rays(edge[i],FOCAL),bank[s],R0@C[0].T@C[keys[i]])-32)
    ref=np.log(np.exp(lp-lp.max()).sum())+lp.max()+np.log(st.prod());print('exact-link limit: filter %.3f brute force %.3f difference %.3f nats'%(z,ref,z-ref));assert abs(z-ref)<.3
    # 3 no links: product of independent views
    for m,i in [(105,1),(107,5)]:
        bk,rw=simulated(m,0);r=rw[i];pr,f=scores(bk,r);E=emission(pr,f,.5,(.2,.1,.2));phi=np.exp(-6.);v=np.flatnonzero(r['V'])
        one=sum(evidence(pr[k:k+1],E[k:k+1],phi,motion(dict(r,V=np.arange(6)==v[k]),'single')) for k in range(len(v)))
        d=np.abs(evidence(pr,E,phi,motion(r,'single'))-one).max();assert d<1e-9;print('no-link limit',m,i,'max difference %.1e'%d)
    # 4 the previous solver and the rigid trajectory reproduce their archives
    with chdir(REPO/'trajectory'):
        import pack
        for m in (7,8):
            h,rw=pack.inputs(m)
            for mode,name in [('dense','dense'),('fusion','fusion4'),('single','single')]:
                meta=json.loads(Path(f'meta{m}{name}.json').read_text());d=np.load(f'int{m}{name}.npz');e=[];u=[]
                for r,x in list(zip(rw,meta))[::3]:
                    if r['V'].any():e.append(np.abs(soft(r,mode)-np.array(x['old'])).max());u.append(np.abs(rigid(r,mode,h)-sum(d[k] for k in x['keys'])).max())
                print('archive',m,mode,'previous solver %.1e rigid integral %.1e'%(max(e),max(u)));assert max(e)<1e-8 and max(u)<1e-8
    # 5 controlled faults at the fitted settings: one link rotated by 20 deg, one skyline replaced by another station's
    c=json.loads((HERE/'config.json').read_text())['linked'];phi=np.exp(c['b']*(c['c']-32));M={k:[] for k in ['exact','one bad link, declared exact','one bad link, failure .01 per link','one bad skyline, no view floor','one bad skyline']}
    for m in (105,107):
        bk,rw=simulated(m,0)
        for r in rw[::2]:
            s=r['station'];n=int(r['V'].sum())
            if n<4:continue
            pr,f=scores(bk,r);E=emission(pr,f,c['b'],(c['sy'],c['st'],2*c['st']));w,fa,cw,cs,U=motion(r,'perfect');margin=lambda z:float(z[s]-np.delete(z,s).max())
            M['exact'].append(margin(evidence(pr,E,phi,(w,fa,cw,cs,U))));Ub=corrupt(U,n//2,exp(np.deg2rad([0,20.,0])),n)
            M['one bad link, declared exact'].append(margin(evidence(pr,E,phi,(w,fa,cw,cs,Ub))));fb=fa.copy()
            for j in range(1,n):
                for i in range(j):fb[0,j*(j-1)//2+i]=1-.99**(j-i)
            M['one bad link, failure .01 per link'].append(margin(evidence(pr,E,phi,(w,fb,cw,cs,Ub))))
            v=np.flatnonzero(r['V'])[n//2];ed=r['edge'].copy();ed[v]=ideal(bk[(s+3)%8],r['C'][r['keys'][v]]);pb,fbad=scores(bk,dict(r,edge=ed));Eb=emission(pb,fbad,c['b'],(c['sy'],c['st'],2*c['st']))
            M['one bad skyline, no view floor'].append(margin(evidence(pb,Eb,np.exp(-32*c['b']),(w,fa,cw,cs,U))));M['one bad skyline'].append(margin(evidence(pb,Eb,phi,(w,fa,cw,cs,U))))
    for k,v in M.items():print('%-36s median margin of the true station %6.1f nats, first in %d/%d'%(k,np.median(v),sum(x>0 for x in v),len(v)))
