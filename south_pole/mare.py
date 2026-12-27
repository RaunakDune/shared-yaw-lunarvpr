"""The unknown bend on simulated mare panoramas whose Sun headings are bent on purpose.  python mare.py OUT REGION... [name=value ...]    BENT=1 bends, BENT=0 leaves the network as it is
none    no Sun        frozen   Sun as frozen in ../sun_heading        selfold   that network with a bend found per panorama
self    network of this study with a bend found per panorama        oracle   the same with the bend known
The answer of the network for the Sun at rel from the camera axis is moved to rel - B sin(rel) + C sin(2 rel + c) + noise, with B from 0 to 25 degrees, C of SD 2 degrees and noise of SD 3 degrees per photograph."""
import time
from match import *
os.environ.setdefault('FLAT',str(FLAT));import importlib.util
sp=importlib.util.spec_from_file_location('sunrun',SUNDIR/'run.py');sr=importlib.util.module_from_spec(sp);sp.loader.exec_module(sr);torch.set_grad_enabled(False);dev='cuda'
sp=importlib.util.spec_from_file_location('polrun',HERE/'run.py');pol=importlib.util.module_from_spec(sp);sp.loader.exec_module(pol)
from joint import sparse
def warp(logp,rng):
    """Log probabilities of one panorama after the deliberate bend. Returns them and B."""
    B=rng.uniform(0,25);C=rng.normal(0,2);c=rng.uniform(0,2*np.pi);p=np.exp(logp-logp.max(1,keepdims=True));p/=p.sum(1,keepdims=True);x=np.arange(0,360,.5);X=np.deg2rad(x);y=x-B*np.sin(X)+C*np.sin(2*X+c);out=np.zeros_like(p)
    for i in range(len(p)):
        q=np.interp(x/5.,np.arange(73),np.r_[p[i],p[i,0]]);e=rng.normal(0,3);np.add.at(out[i],np.rint((y+e)/5).astype(int)%72,q)
    return np.log(out/out.sum(1,keepdims=True)+1e-6),B
if __name__=='__main__':
    q=dict(pol.Q0,lim=1.5,kd=0.,pd=.1);s=dict(pol.S);regs=[];rows=[];ms=os.environ.get('METHODS','none,frozen,selfold,self,oracle').split(',');vs=os.environ.get('VIEWS','all,six').split(',');bent=os.environ.get('BENT','1')=='1';D_=Path(os.environ.get('MARE',SUNDIR/'data'));sr.D_=D_;t0=time.time()
    for a in sys.argv[2:]:
        if '=' in a:k,v=a.split('=');(s if k in s else q)[k]=float(v)
        else:regs.append(a)
    for reg in regs:
        D,S,U_=sr.load(reg);n=len(S);h,d=U_.skyline((S[:,None]+pol.P[None]).reshape(-1,2),eye=1.55);w=1/(q['s0']**2+torch.rad2deg(q['s1']/d)**2);B=[(h,w,torch.full_like(h,.5))]
        for j in range(n):
            o=np.load(D_/f'obs{reg}_{j}.npz');zo=np.load(D_/f'sun{reg}_{j}.npz')['logp'];fn=D_/f'new{reg}_{j}.npz';zn=np.load(fn)['logp'] if fn.exists() else zo;Bt=0.
            if bent:zo,Bt=warp(zo,np.random.default_rng(760000+100*int(reg)+j));zn,_=warp(zn,np.random.default_rng(760000+100*int(reg)+j))
            for links in os.environ.get('LINKS','full,sparse').split(','):
                g=np.asarray(sparse(o['group_clean'],reg,j) if links=='sparse' else o['group_clean']);y,m,vis,ax=stitch(o['edge'],600.,o['R_clean'],g,q)
                for which in vs:
                    v=pol.pick(len(y),which);G=first(B,y[v],m[v],m[v],g[v],q);lo,ln=(torch.as_tensor(z[v],dtype=torch.float32,device=dev) for z in (zo,zn));az=float(o['sun'][0])
                    for name in ms:
                        if name=='none':L,info=second(G,B,n,q)
                        else:
                            ss=dict(pol.S0,flat=.5,most=0.,soft=0.) if name=='frozen' else s;b,lw=pol.bends(ss) if name!='oracle' else (np.array([Bt]),torch.zeros(1,device=dev));L,info=second(G,B,n,q,sunlight(lo if name in ('frozen','selfold') else ln,ax[v],g[v],az,ss,b),lw)
                        L=L.cpu().numpy().astype(float);l=L-np.logaddexp.reduce(L);rows.append((int(reg),links,which,name,j,int(L.argmax()==j),-l[j]/np.log(2),Bt,float(info['bend'][j]),L))
    np.savez_compressed(HERE/f'data/dev_{sys.argv[1]}.npz',**{k:np.array([r[i] for r in rows]) for i,k in enumerate(('block','links','views','method','site','hit','bits','bent','bend','score'))},q=json.dumps(q),s=json.dumps(s))
    print(sys.argv[1],{k:v for k,v in {**s,**q}.items() if v!={**pol.S,**pol.Q0}.get(k)},round(time.time()-t0),'s',flush=True)
