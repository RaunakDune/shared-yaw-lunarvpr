"""Station scores on simulated panoramas with and without the Sun.  FLAT=... python run.py OUT REGION... [name=value ...]    LINKS=sparse,full METHODS=... VIEWS=all,six
none      matcher of flat_sites, no Sun            sun     heading of every group from the Sun and the time
listed    no position search, no Sun               listed_sun   no position search, with the Sun
join      Sun with unknown azimuth, so that it only joins the groups (sparse links and all views only)        exact   true headings, 1 degree        reversed   Sun turned by 180 degrees"""
import os,time
from joint import *
torch.set_grad_enabled(False);dev='cuda';Q=json.loads((FLAT/'config.json').read_text())['settings'];D_=SUN/'data';S0=dict(hot=1.,eps=.05,own=.5,w=1.);S0=json.loads((SUN/'config.json').read_text())['sun'] if (SUN/'config.json').exists() and not os.environ.get('DEFAULTS') else S0
P=base.lattice(60.,8.);C0=int(np.argmin(np.hypot(*P.T)))
def shift(reg,n,radius=50.):w=np.random.default_rng(590000+int(reg));a=w.uniform(0,2*np.pi,n);r=radius*np.sqrt(w.random(n));return np.c_[r*np.cos(a),r*np.sin(a)]
def load(reg):D=np.load(D_/f'region{reg}.npz');S=D['sites']+shift(reg,len(D['sites']));return D,S,Surface(D['map'].astype('f')/50,2.,D['far'],120.,dev)
def pick(n,which):return np.arange(n) if which=='all' else np.unique(np.rint(np.arange(6)*n/6).astype(int))
def priors(ms,lp,axis,g,sun,yaw,s):
    o=dict(none=None,sun=sunlight(lp,axis,g,sun,s),reversed=sunlight(lp,axis,g,sun+180,s));o['exact']=exact(axis,g,yaw) if yaw is not None else None;return [o[k] for k in ms]
def roll(pr,f):return {g:np.roll(l,f) for g,l in pr.items()}
if __name__=='__main__':
    s=dict(S0);q=dict(Q);regs=[];rows=[];ms=os.environ.get('METHODS','none,sun,listed,listed_sun,exact,reversed').split(',');vs=os.environ.get('VIEWS','all').split(',');t0=time.time()
    for a in sys.argv[2:]:
        if '=' in a:k,v=a.split('=');(s if k in s else q)[k]=float(v)
        else:regs.append(a)
    near=[m for m in ms if m in ('none','sun','exact','reversed')];lst=[m for m in ms if m.startswith('listed')]
    for reg in regs:
        D,S,U=load(reg);n=len(S);h,d=U.skyline((S[:,None]+P[None]).reshape(-1,2),eye=1.55);k0=np.arange(n)*len(P)+C0
        for j in range(n):
            f=D_/f'obs{reg}_{j}.npz'
            if not f.exists():continue
            o=np.load(f);z=np.load(D_/f'sun{reg}_{j}.npz')['logp'];place=o['eye'][:,:2].mean(0)
            for links in os.environ.get('LINKS','sparse').split(','):
                g=sparse(o['group_clean'],reg,j) if links=='sparse' else o['group_clean'];y,m,g,ax=stitch(o['edge'],600.*float(o['fs']) if os.environ.get('TRUEF') else 600.,o['R_clean'],g)
                for which in vs:
                    v=pick(len(y),which);A_=(z[v],ax[v],g[v],float(o['sun'][0]),o['yaw'][v],s);R=list(zip(near,locate(h,d,y[v],m[v],g[v],q,n,priors(near,*A_))))
                    if lst:R+=list(zip(lst,locate(h[k0],d[k0],y[v],m[v],g[v],q,n,[None if l=='listed' else sunlight(*A_[:4],s) for l in lst])))
                    if 'join' in ms and links=='sparse' and which=='all':
                        p0=sunlight(*A_[:4],s);T=locate(h,d,y[v],m[v],g[v],q,n,[roll(p0,f) for f in range(0,720,20)]);R.append(('join',(torch.logsumexp(torch.stack([t[0] for t in T]),0)-np.log(36),None)))
                    for name,(L,info) in R:L=L.cpu().numpy().astype(float);lp=L-np.logaddexp.reduce(L);e=-1. if info is None or name.startswith('listed') else float(np.hypot(*(P[info['position'][j]]+shift(reg,n)[j]-place)));rows.append((int(reg),links,which,name,j,int(L.argmax()==j),-lp[j]/np.log(2),e,len(np.unique(g[v])),L))
    np.savez_compressed(D_/f'dev_{sys.argv[1]}.npz',**{k:np.array([r[i] for r in rows]) for i,k in enumerate(('region','links','views','method','site','hit','bits','error','groups','score'))},q=json.dumps(q),s=json.dumps(s))
    print(sys.argv[1],{**{k:v for k,v in s.items() if v!=S0.get(k)},**{k:v for k,v in q.items() if v!=Q.get(k)}},round(time.time()-t0),'s')
    for l in sorted({r[1] for r in rows}):
        for w in vs:print('  ',l,w,' | '.join('%s %d/%d %.3f'%(k,sum(r[5] for r in x),len(x),np.mean([r[6] for r in x])) for k in ms for x in [[r for r in rows if r[1]==l and r[2]==w and r[3]==k]]),'| median position error, no Sun %.0f m, Sun %.0f m'%tuple(np.median([r[7] for r in rows if r[1]==l and r[2]==w and r[3]==k] or [0]) for k in ('none','sun')),flush=True)
