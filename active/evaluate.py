from policy import *

def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)

def measure(p,s):
    return np.array([int(p[s]==p.max() and (p==p.max()).sum()==1),
                     -np.log2(p[s]),p.max(),((p-np.eye(len(p))[s])**2).sum()])

def replay(cfg):
    decisions=[];plans=[]
    for m in test+apollo:
        groups,y,H,P,B=load(m)
        Q=channel(H,cfg['scale'])
        physical=channel(H,2*np.sqrt(3)/np.pi)
        for j,(ids,s) in enumerate(zip(groups,y)):
            A,D=P[ids],B[ids]
            n=len(ids)
            for mode in ['eig','spread','sequence','all','random']:
                for r in range(32 if mode=='random' else 1):
                    out=run(A,D,Q,cfg['temp'],mode,100000*m+100*j+r,n if mode=='all' else 8)
                    for k,(p,chosen) in out.items():
                        if mode=='all' and k<n:continue
                        if k==2 and mode!='eig':continue
                        hit,cost,conf,brier=measure(p,s)
                        decisions.append(dict(region=m,group=j,mode=mode,rep=r,k=k,truth=s,
                            pred=p.argmax(),hit=hit,bits=cost,conf=conf,brier=brier,
                            frames=' '.join(map(str,chosen))))
                        if mode=='eig' and k in [2,6]:
                            # Prospective compass-referenced next look with a known yaw.
                            g=gain(p,physical[:,:,::6].reshape(len(H),60,16))
                            a=g[:12].argmax()
                            b=g[12:].argmax()+12
                            plans.append(dict(region=m,group=j,k=k,stay=g[a],move=g[b],
                                extra=max(0,g[b]-g[a]),direction='NESW'[b//12-1],
                                look=(b%12)*30,stay_look=a*30))
    save('decisions',decisions)
    save('plans',plans)
    rows=[]
    for regions in [test,[15],[16],[17],apollo]:
        for mode,k in [('eig',2)]+[(v,k) for k in (4,6,8) for v in ('eig','spread','sequence','random')]+[('all',0)]:
            subset=[d for d in decisions if d['region'] in regions and d['mode']==mode and (not k or d['k']==k)]
            arr=np.array([[d[f] for f in ['hit','bits','conf','brier']] for d in subset])
            rows.append(dict(set='-'.join(map(str,regions)),mode=mode,k=k,
                    hits=arr[:,0].sum()/(32 if mode=='random' else 1),
                    **dict(zip(['accuracy','loss','confidence','brier'],arr.mean(0)))))
    save('summary',rows)

def movement():
    # Exact two-look experiment with all 16 x 16 measurement realizations.
    result=[]
    sigma=json.loads(Path('../observability/config.json').read_text())['sigma']
    for m in [2,4,6,8,10,11,15,16,17]:
        H=np.load(f'../observability/bank{m}.npz')['H'].astype(float)
        H=H.reshape(len(H),5,9,72,10).mean(-1)
        def model(res,ix):
            return channel(H[:,res][:,ix],sigma*np.sqrt(3)/np.pi)[:,:,::6].reshape(len(H),60,16)
        Q=model(0,[0,1,2,3,4])
        for case,T in [('matched',Q),('40m',model(3,[0,1,2,3,4])),('long',model(0,[0,5,6,7,8]))]:
            # long means a 60 m executed move versus a 15 m planned move.


            sums={}
            for first in range(12):
                for outcome in range(16):
                    prior=Q[:,first,outcome]
                    p=prior/prior.sum()
                    truth=T[:,first,outcome]/(12*len(T))
                    g=gain(p,Q)
                    g[first]=-np.inf
                    opts=dict(opposite=(first+6)%12,rotate=g[:12].argmax(),
                              walk=12+g[12:].argmax(),joint=g.argmax())
                    for mode,a in opts.items():
                        post=p[:,None]*Q[:,a]
                        post/=post.sum(0)
                        joint=truth[:,None]*T[:,a]
                        acc=joint[post.argmax(0),np.arange(16)].sum()
                        loss=-(joint*np.log2(post.clip(1e-300))).sum()
                        sums.setdefault(mode,np.zeros(5))
                        sums[mode]+=[acc,loss,truth.sum()*g[a],truth.sum()*(a>=12),joint.sum()]
            for mode,(acc,loss,bits,walk,mass) in sums.items():
                assert abs(mass-1)<1e-8
                result.append(dict(region=m,case=case,mode=mode,accuracy=acc,loss=loss,
                                   predicted_bits=bits,walk_rate=walk))
    save('motion',result)

def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f

if __name__=='__main__':
    verify()
    replay(json.loads(Path('config.json').read_text()))
    movement()
