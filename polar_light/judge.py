"""Image networks side by side on simulation.   python judge.py SET NETS...      NET is NAME=FILE[*a][+FILE[*a]...], every FILE with :SIDE. pub:322 is SALAD as published.
val (ground_pl.py, near ground under four Suns), documents and panorama (calibration ground of ../galatea2, 741 to 753). Right first choices from six photographs."""
from nets_pl import *
import json,time
def near(D):
    out={}
    for f in sorted(Path(D).glob('*.npz'),key=lambda p:int(p.stem)):z=np.load(f);out[int(f.stem)]=(z['I'],str(z['kind']),float(z['fov']))
    return out
def near_describe(net,I,side):n=I.shape;D,w=see(net,I.reshape(-1,*n[-2:]),side);return D.reshape(*n[:4],-1),w.reshape(n[:4])
def near_score(Ds,Ws):
    """hits: test, old, new, place"""
    out={'light':[],'side':[]}
    for t,P in (('light',[(p,a,p,b) for p in (0,1) for a in range(4) for b in range(4) if a!=b]),('side',[(p,a,1-p,b) for p in (0,1) for a in range(4) for b in range(4)])):
        for p,a,q,b in P:
            s=0
            w=sum(W[:,q,b] for W in Ws)[:,None]
            m=sum(torch.einsum('iad,jbd->ijab',D[:,q,b],D[:,p,a]) for D in Ds).amax(3);s=(m*w).mean(2)
            out[t].append((s.argmax(1)==torch.arange(12,device=dev)).cpu().numpy())
    return {k:np.array(v) for k,v in out.items()}
def parse(x):
    n,r=x.split('=');out=[]
    for q in r.split('+'):f,side=q.rsplit(':',1);f,a=(f.split('*')+['1'])[:2];out.append((f,float(a),int(side)))
    return n,out
if __name__=='__main__':
    S=sys.argv[1].split(',');B=Bank();V=near(H/'val') if 'val' in S else {};G={m:places(G2/f'data_{m}',['741','742','743','744','751','752','753']) for m in ('documents','panorama') if m in S};f=H/'data/judge.json';J=json.loads(f.read_text()) if f.exists() else {}
    for x in sys.argv[2:]:
        n,N=parse(x);t=time.time();res={};DD={g:[] for g in V};WW={g:[] for g in V};SS={m:{} for m in G}
        for p,a,side in N:
            net=B.mix(p if p in ('pub','ft2','A','C') else str(H/p),a)
            for g,(I,_,_) in V.items():D,w=near_describe(net,I,side);DD[g].append(D);WW[g].append(w)
            for m,P in G.items():
                for b,v in P.items():
                    R=[see(net,r,side)[0] for _,r in v]
                    for j,(q,_) in enumerate(v):Q,w=see(net,q,side);k=len(Q);i=np.unique(np.rint(np.arange(6)*k/6).astype(int)) if k>6 else np.arange(k);SS[m].setdefault((b,j),[]).append(([(Q[i]@r.T) for r in R],w[i]))
        if V:
            h={g:near_score(D,WW[g]) for g,D in DD.items()}
            for t_ in ('light','side'):res[t_]=float(np.mean([h[g][t_].mean() for g in h]));res[t_+' rocks']=float(np.mean([h[g][t_].mean() for g in h if V[g][1]!='none']))
        for m in G:res[m]=float(np.mean([int((torch.stack([sum(c).amax(1) for c in zip(*[s for s,_ in v])])*sum(w for _,w in v)).mean(1).argmax())==k[1] for k,v in SS[m].items()]));res[m+' plain']=float(np.mean([int(torch.stack([sum(c).amax(1) for c in zip(*[s for s,_ in v])]).mean(1).argmax())==k[1] for k,v in SS[m].items()]))
        J.setdefault(n,{}).update(res);print('%-26s'%n,*['%s %4.1f'%(k,100*v) for k,v in res.items()],round(time.time()-t),'s',flush=True);J_=json.loads(f.read_text()) if f.exists() else {};J_.setdefault(n,{}).update(res);f.write_text(json.dumps(J_))
