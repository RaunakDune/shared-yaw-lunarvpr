"""Robust active selection, run from robust_active/."""
import sys
sys.path.insert(0,'../active')
from policy import *
from evaluate import save,measure
old=json.loads(Path('../active/config.json').read_text())
map_train=[0,1,3,5,7,9]
map_test=[2,4,6,8,10,11]
weights=[0,.1,.25,.5,1,2,4,8,16]
prices=[0,.002,.005,.006,.007,.008,.009,.01,.02,.05,.1,.25,1,5]

def views(H):
    Q=channel(H[:,0],old['scale'])
    blur=sum(np.roll(H[:,0],i,axis=1) for i in range(-2,3))/5
    noisy=.8*channel(blur,old['scale'])+.2/16
    return Q,noisy

def choose(A,B,V,weight,robust=True,stop=8):
    n=len(A)
    h=headings(n)
    grids=[h]+[(h[:,:1]+np.rint(np.repeat([-1,1],36)[:,None]*
        min(24,360/n)*speed*np.arange(n)/5).astype(int))%72 for speed in [.8,1.2]]
    ids=[0,1]
    results={}
    while True:
        p,w=state(A,B,ids,h,old['temp'])
        k=len(ids)
        if k in [4,6,8]:results[k]=(p,ids.copy())
        if k>=stop:return results
        gains=[gain(p,forecast(V[0],w,h))]
        if robust:
            for alt in grids:
                altw=w if alt is h else state(A,B,ids,alt,old['temp'])[1]
                gains.append(gain(p,forecast(V[1],altw,alt)))
        g=np.min(gains,0).clip(0)
        g[ids]=0
        delta=np.abs(np.arange(n)[:,None]-ids)*min(24,360/n)
        gap=np.minimum(delta,360-delta).min(1)
        # Dimensionless tradeoff, normalized separately at each decision.
        utility=g/max(g.max(),1e-12)+weight*gap/gap.max()
        utility[ids]=-np.inf
        ids.append(int(utility.argmax()))

def fit_images():
    losses=[]
    for m in train:
        groups,y,H,P,B=load(m)
        V=views(H)
        block=[]
        for weight in weights:
            loss=[]
            for ids,s in zip(groups,y):
                out=choose(P[ids],B[ids],V,weight)
                loss.extend(-np.log2(p[s]) for p,_ in out.values())
            block.append(np.mean(loss))
        losses.append(block)
    return losses

def maps(m):
    H=np.load(f'../observability/bank{m}.npz')['H'].astype(float)
    H=H.reshape(len(H),5,9,72,10).mean(-1)
    sd=json.loads(Path('../observability/config.json').read_text())['sigma']
    def build(res,long=False,noise=1):
        ix=[0,5,6,7,8] if long else [0,1,2,3,4]
        return channel(H[:,res][:,ix],sd*noise*np.sqrt(3)/np.pi)[:,:,::6].reshape(len(H),60,16)
    return np.stack([build(0),build(3),build(0,True),build(0,noise=2),build(4,True,1.5)])

def info(p,Q):
    # p[history,station] or p[query,station]
    dist=(p@Q.reshape(len(Q),-1)).reshape(len(p),60,16)
    return (entropy(dist)-p@entropy(Q)).clip(0)

def actions(g,cost):
    return (g-cost*(np.arange(60)>=12)).argmax(1)

def motion(m,fit=False):
    models=maps(m)
    Q=models[0]
    ix=np.arange(192)
    def evidence(T):
        return T[:,:12].reshape(len(T),-1).T
    def belief(T):
        x=evidence(T)
        return x/x.sum(1,keepdims=True)
    nominal=info(belief(Q),Q)
    worst=np.min([info(belief(T),T) for T in models[:4]],0)
    for g in [nominal,worst]:g[ix,ix//16]=-np.inf
    policies={'rotate':nominal[:,:12].argmax(1),'free':actions(nominal,0)}
    for cost in prices:
        policies['robust'+str(cost)]=actions(worst,cost)
        if not fit:policies['nominal'+str(cost)]=actions(nominal,cost)
    if not fit:
        cfg=json.loads(Path('config.json').read_text())
        gap=np.abs(ix[:,None]//16-np.arange(60)%12)
        gap=np.minimum(gap,12-gap)/6
        combined=worst+cfg['weight']*worst.max(1,keepdims=True)*gap
        policies['combined']=actions(combined,cfg['cost'])
    output=[]
    for name,a in policies.items():
        raw=evidence(Q)[:,:,None]*Q[:,a].transpose(1,0,2)
        post=raw/raw.sum(1,keepdims=True)
        for case,T in zip(['native','40m','long','noise','compound'],models):
            if fit and case=='compound':continue
            joint=evidence(T)[:,:,None]*T[:,a].transpose(1,0,2)/(12*len(T))
            assert abs(joint.sum()-1)<1e-9
            hit=np.take_along_axis(joint,post.argmax(1)[:,None,:],axis=1).sum()
            loss=-(joint*np.log2(post.clip(1e-300))).sum()
            walk=joint[a>=12].sum()
            output.append(dict(region=m,case=case,policy=name,hit=hit,loss=loss,walk=walk))
    return output

def fit_all():
    loss=fit_images()
    rows=sum([motion(m,True) for m in map_train],[])
    stats=[]
    for cost in prices:
        bycase=[]
        for case in ('native','40m','long','noise'):
            sub=[r for r in rows if r['case']==case and r['policy']=='robust'+str(cost)]
            bycase.append([np.mean([r[k] for r in sub]) for k in ['loss','walk']])
        stats.append([cost,*np.max(bycase,0)])
    best=min([r for r in stats if r[2]<=.2],key=lambda r:r[1])
    return dict(weights=weights,loss=loss,weight=weights[np.mean(loss,0).argmin()],
                price_grid=stats,cost=best[0])

if __name__=='__main__':
    c=fit_all()
    print(c)
    Path('config.json').write_bytes((json.dumps(c,indent=2)+'\n').encode())
