"""Depth reliability and relative terrain relief. Run from structure/."""
from reconstruct_tracks import *
train=[0,2];cal=[4,6];test=[1,3,5,7];real=[15,16,17]
beta=json.load(open('../geograph/config.json'))['beta']
arms=['pivot','full','reverse','pairs','uniform','absolute','flat']
def save(file,rows):
    with open(file+'.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader();writer.writerows(rows)
def features(x):
    r,err,lever,span,n,last,inf,ok=x[:,4:].T
    return np.column_stack([np.ones(len(x)),np.log(r.clip(1,100)),np.log1p(err/.002),
      np.log1p(lever/.01),np.log1p(span/.01),np.log1p(lever/r.clip(1)*250),
      np.minimum(n,5)-2,np.log1p(last.clip(0,.1)/.005)*(n>=3),
      np.log1p(inf.clip(0,.1)/.005)*(n>=3),abs(x[:,2])])
def valid(x):
    return (x[:,4]>1)&(x[:,4]<100)&(x[:,5]<.02)&(x[:,6]>.005)&(x[:,11]>0)
def depthdata(ms):
    a=[];y=[]
    for m in ms:
        d=np.load(f'cloud{m}.npz')
        for j in range(12):
            x=d[f'x{j}'];ok=valid(x)
            a.append(features(x[ok]))
            y.extend(abs(x[ok,4]/d[f'd{j}'][ok]-1)<.25)
    return np.concatenate(a),np.array(y)
def sigmoid(x):return 1/(1+np.exp(-x.clip(-40,40)))
def learn():
    a,y=depthdata(train)
    w=np.zeros(a.shape[1])
    for _ in range(25):
        q=sigmoid(a@w)
        w-=np.linalg.solve(a.T@((q*(1-q))[:,None]*a)+np.eye(len(w)),a.T@(q-y)+w)
    return w

def evidence(x,Q,radius,grid,step,w,key):
    mask=valid(x)
    if key=='pairs':mask&=x[:,8]==2
    else:mask&=(x[:,8]>=3)&(x[:,9]<.015)
    x=x[mask]
    N=Q.shape[1]
    if len(x)<2:return np.zeros(N),0
    c=x[:,0].astype(int);ranges=x[:,4]
    rel=sigmoid(features(x)@w)
    if key=='uniform':rel[:]=1
    # Anchor each triangulated point to the first camera in its track.
    dirs=np.einsum('ni,nkij->knj',x[:,1:4],Q[c])
    P=radius*b.unit(Q[c,:,2].transpose(1,0,2)*[1,0,1])+ranges[None,:,None]*dirs
    ox,oz=np.tile(offset,(len(grid),1)).T[:,:,None]
    g=np.repeat(grid,5,0)
    sign=-1 if key=='reverse' else 1
    H=sample(g,step,ox+sign*P[...,0],oz+sign*P[...,2])-sample(g,step,ox,oz)
    z=P[...,1]+1.6
    sig=np.hypot(.18+.02*ranges,.003*ranges**2/x[:,6]*(.06+abs(dirs[...,1])))
    def robust(t):return 1/(1+t*t)
    if key=='absolute':
        values=robust((z-H)/sig)-robust(z/sig)
        return (np.nan_to_num(values)*rel).sum(1)/(len(x)+3),len(x)
    # Select pairs from image-only track indices, independent of candidate station.
    i,j=np.triu_indices(len(x),1)
    if len(i)>4096:
        ix=np.random.default_rng(709).choice(len(i),4096,replace=False)
        i,j=i[ix],j[ix]
    dy=z[:,i]-z[:,j]
    dh=H[:,i]-H[:,j]
    if key=='flat':dh=np.zeros_like(dh)
    scale=np.hypot(sig[:,i],sig[:,j])
    v=robust((dy-dh)/scale)-robust(dy/scale)
    horizontal=np.hypot(P[:,i,0]-P[:,j,0],P[:,i,2]-P[:,j,2])
    a=rel[i]*rel[j]
    score=np.nan_to_num(v)*(horizontal>=step)*a
    return score.sum(1)/(len(i)+6),len(x)

def raw(m,w):
    d=np.load(f'cloud{m}.npz');grid=d['grid'];step=int(d['step'])
    U=[];A=[];rows=[];points=[]
    for j in range(len(d['y'])):
        x,Q,r,v=[d[k+str(j)] for k in 'xqrv']
        a=beta*(v.reshape(-1,5)+opt.prior)/np.sqrt(len(Q))
        U.append(a)
        values=[]
        for key in arms[1:]:
            score,n=evidence(x,Q,r,grid,step,w,key)
            if key=='full':support=n
            values.append(score.reshape(-1,5))
        A.append(values)
        k=valid(x)&(x[:,8]>=3)
        rows.append(dict(region=m,group=j,tracks=len(x),radius=float(r),multi=int(sum(x[:,8]>=3)),
          valid=int(valid(x).sum()),testable=int(k.sum()),support=support,active=int(np.ptp(values[0])>1e-10)))
        if len(x):
            for i in np.where(k)[0]:
                points.append(dict(region=m,group=j,track=i,views=int(x[i,8]),depth=x[i,4],
                  confidence=sigmoid(features(x[i:i+1])@w)[0],lever=x[i,6],last=x[i,9],rotation=x[i,10],
                  truth=d[f'd{j}'][i] if m<8 else ''))
    return np.array(U),np.array(A),d['y'],rows,points

def logits(U,A,key,weight):
    base=U.max(2)
    if key=='pivot':return base
    return base+np.logaddexp.reduce(U+weight*A[:,arms.index(key)-1],2)-np.logaddexp.reduce(U,2)
def metrics(z,y):
    log=z-np.logaddexp.reduce(z,1)[:,None]
    p=np.exp(log)
    pred=z.argmax(1)
    pred[(z==z.max(1,keepdims=True)).sum(1)>1]=-1
    return pred,-log[np.arange(len(y)),y]/np.log(2),p.max(1),((p-np.eye(p.shape[1])[y])**2).sum(1)
def fit():
    w=learn()
    sets=[raw(m,w) for m in cal]
    grid=[]
    for t in [0,.5,2,8,32,128,512]:
        values=[metrics(logits(U,A,'full',t),y)[1] for U,A,y,*_ in sets]
        grid.append([float(np.mean(values)),t])
    return dict(model=w.tolist(),grid=grid,weight=min(grid)[1],positive=min(grid[1:])[1])
if __name__=='__main__' and sys.argv[1:]==['fit']:
    cfg=fit()
    print(cfg)
    Path('config.json').write_bytes((json.dumps(cfg,indent=2)+'\n').encode())
