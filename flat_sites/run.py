"""Positions, skylines and scores for the simulated regions. The settings come from config.json once it exists.  python run.py OUT REGION... [name=value ...]    VIEWS=all|six ARMS=obs,gear METHODS=..."""
import os,time
from locate import *
torch.set_grad_enabled(False);dev='cuda';Q0=dict(s0=.07,s1=.4,tau=.4,big=8.,cut=20.,a=.15,psi=1.5,iter=2,eps=.05);Q0=json.loads((HERE/'config.json').read_text())['settings'] if (HERE/'config.json').exists() and not os.environ.get('DEFAULTS') else Q0;STEP=float(os.environ.get('STEP','8'))
P=lattice(60.,STEP);C0=int(np.argmin(np.hypot(*P.T)))
def shift(reg,n,radius=50.):
    """The listed coordinates lie up to 50 m from the place where the camera turned."""
    w=np.random.default_rng(590000+int(reg));a=w.uniform(0,2*np.pi,n);r=radius*np.sqrt(w.random(n));return np.c_[r*np.cos(a),r*np.sin(a)]
def load(reg):
    D=np.load(HERE/f'data/region{reg}.npz');S=D['sites']+shift(reg,len(D['sites']));return D,S,Surface(D['map'].astype('f')/50,2.,D['far'],120.,dev)
def banks(U,S,methods):
    n=len(S);G=(S[:,None]+P[None]).reshape(-1,2);o={}
    if 'search' in methods or 'center' in methods:h,d=U.skyline(G,eye=1.55);k=np.arange(n)*len(P)+C0;o['search']=(h,d);o['center']=(h[k],d[k])
    if 'far' in methods:o['far']=U.skyline(G,eye=1.55,least=500.)
    return {k:o[k] for k in methods}
def pick(n,which):return np.arange(n) if which=='all' else np.unique(np.rint(np.arange(6)*n/6).astype(int))
if __name__=='__main__':
    q=dict(Q0);regs=[];rows=[];ms=os.environ.get('METHODS','center,far,search').split(',');vs=os.environ.get('VIEWS','all,six').split(',');t0=time.time()
    for a in sys.argv[2:]:
        if '=' in a:k,v=a.split('=');q[k]=float(v)
        else:regs.append(a)
    for reg in regs:
        D,S,U=load(reg);B=banks(U,S,ms);n=len(S)
        for arm in os.environ.get('ARMS','obs,gear').split(','):
            for j in range(n):
                f=HERE/f'data/{arm}{reg}_{j}.npz'
                if not f.exists():continue
                o=np.load(f);y,m,g=stitch(o['edge'],600.,o['R_clean'],o['group_clean'])
                for which in vs:
                    k=pick(len(y),which)
                    for name,(h,d) in B.items():
                        z,info=locate(h,d,y[k],m[k],g[k],q,n);z=z.cpu().numpy().astype(float);lp=z-np.logaddexp.reduce(z);e=-1. if info is None or name=='center' else float(np.hypot(*(P[info['position'][j]]+shift(reg,n)[j]-o['eye'][:,:2].mean(0))));rows.append((int(reg),arm,which,name,j,int(z.argmax()==j),-lp[j]/np.log(2),e,z))
    np.savez_compressed(HERE/f'data/dev_{sys.argv[1]}.npz',**{k:np.array([r[i] for r in rows]) for i,k in enumerate(('region','arm','views','method','site','hit','bits','error','score'))},q=json.dumps(q))
    print(sys.argv[1],{k:v for k,v in q.items() if v!=Q0.get(k)},round(time.time()-t0),'s')
    for arm in sorted({r[1] for r in rows}):
        for w in vs:
            print('  ',arm,w,' | '.join('%s %d/%d %.3f'%(k,sum(r[5] for r in x),len(x),np.mean([r[6] for r in x])) for k in ms for x in [[r for r in rows if r[1]==arm and r[2]==w and r[3]==k]]),'| median position error %.0f m'%np.median([r[7] for r in rows if r[1]==arm and r[2]==w and r[3]=='search'] or [0]),flush=True)
