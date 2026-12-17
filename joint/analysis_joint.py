"""Joint finite-pose and lighting scores. Fit uses only simulations."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,'../dense')
import evaluate as e

lock=Path('joint.sha256')
def verify():
    for row in lock.read_text().splitlines():
        h,p=row.split()
        name=Path(p)
        if not name.is_file():name=Path(name.name)
        if hashlib.sha256(name.read_bytes()).hexdigest()!=h:raise ValueError(p)

def read(tag):
    a=np.load(f'joint{tag}.npz')
    g=a['ground'].astype(float)
    p=a['pose']
    x=np.concatenate([p[...,:1],g],axis=-1)
    x[a['vis']<.1]=0
    return x

# Channels are skyline, internal ridge, rim, then 16 solar correlations.
def prepare(x,model):
    z=x[:,:,:1] if model in ('sky','single','oneSunSum') else x
    v=z[...,:3].copy()
    l=z[...,3:]
    if model in ('sky','poseSky'):
        v[...,1:]=0
        l=np.zeros_like(l[...,:1])
    if model in ('single','poseMaxSun'):l=l.max(-1,keepdims=True)
    return v,l

def logits(inputs,w,gradient=False):
    v,l=inputs
    a=(v@w[:3])[...,None]+l*w[3]
    peak=a.max((2,3))
    p=np.exp(a-peak[:,:,None,None])
    z=peak+np.log(p.mean((2,3)))
    if not gradient:return z
    p/=p.sum((2,3),keepdims=True)
    return z,np.concatenate([(p.sum(3)[...,None]*v).sum(2),(p*l).sum((2,3))[...,None]],2)

def fit(x,y,model):
    inputs=prepare(x,model)
    idx=np.arange(len(y)),y
    def loss(w):
        z,g=logits(inputs,w,True)
        lp=z-np.logaddexp.reduce(z,axis=1)[:,None]
        err=np.exp(lp)
        err[idx]-=1
        return -lp[idx].mean()+.005*(w@w),(err[...,None]*g).sum((0,1))/len(y)+.01*w
    # Projected gradient with backtracking from two deterministic starts.
    def solve(w):
        rate=1.
        f,g=loss(w)
        for i in range(250):
            trial=np.clip(w-rate*g,0,8)
            t,b=loss(trial)
            if t<=f+.001*g@(trial-w):
                w,f,g=trial,t,b
                if abs(w-np.clip(w-g,0,8)).max()<1e-6:break
                rate=min(rate*1.4,20.)
            else:rate*=.5
        return f,w
    return min([solve(np.array(w)) for w in [[1.,0.,0.,0.],[.8,.1,.05,1.]]],key=lambda t:t[0])[1].tolist()

models=['sky','poseSky','single','oneSunSum','poseMaxSun','full']
def standard(x,scale):
    return x/np.r_[scale[:3],np.repeat(scale[3],16)]

def train():
    if lock.exists():raise RuntimeError('locked')
    x=np.concatenate([read(i) for i in (0,2,4,6)])
    y=np.tile(np.repeat(np.arange(12),6),4)
    v=np.concatenate([x[:,:,0,:3],x[:,:,0,3:].max(-1,keepdims=True)],2)
    scale=np.maximum(.01,np.sqrt(v.var(1).mean(0)))
    weights={k:fit(standard(x,scale),y,k) for k in models}
    Path('joint.json').write_bytes((json.dumps(dict(scale=scale.tolist(),weights=weights),indent=2)+'\n').encode())

def evaluate(tag,cfg):
    m=int(str(tag).split('_')[0])
    x=read(tag)
    from contextlib import chdir
    with chdir('../dense'):y=e.load(m)[1]
    X=standard(x,cfg['scale'])
    a={k:e.score(logits(prepare(X,k),w),y) for k,w in cfg['weights'].items()}
    old=json.loads(Path('../dense/fit.json').read_text())
    v=np.concatenate([x[:,:,0,:3],x[:,:,0,3:].max(2,keepdims=True)],2)
    a['previous']=e.score(np.clip((v-v.mean(1,keepdims=True))/old['scale'],-5,5)@old['weights']['full'],y)
    # Equal weights across ablations here refer to the same learned joint parameters.
    w=cfg['weights']['full']
    for n in (1,3):a[f'keep{n}']=e.score(logits(prepare(X[:,:,:n],'full'),w),y)
    v,l=prepare(X,'full')
    joint=(v@w[:3])[...,None]+l*w[3]
    a['max']=e.score(joint.max((2,3)),y)
    return a,y,joint

def angles(data):
    truth=np.repeat(np.load('truth_sim.npz')['angles'].reshape(-1,5),2,axis=0)
    P=np.concatenate([np.load(f'joint{i}.npz')['pose'] for i in (1,3,5,7)])
    y=np.concatenate([b for _,b,_ in data])
    idx=np.arange(len(y)),y
    J=np.concatenate([j for _,_,j in data])[idx]
    k=J.reshape(len(y),-1).argmax(1)
    def diff(x):return abs((x+180)%360-180)
    err=diff(P[idx][:,:,1]-truth[:,0,None])
    print('true site yaw within 10 deg, first / joint MAP / oracle',*(int((a<=10).sum()) for a in [err[:,0],err[np.arange(len(y)),k//16],err.min(1)]))
    print('solar azimuth within 45 deg',sum(diff(k%8*45-truth[:,3])<=45),len(y))

def report(real):
    cfg=json.loads(Path('joint.json').read_text())
    tags=[15,16,17] if real else [1,3,5,7]
    data=[evaluate(m,cfg) for m in tags]
    pooled={k:np.concatenate([a[k] for a,y,j in data]) for k in data[0][0]}
    e.show('Apollo' if real else 'simulation',pooled)
    for k in ['sky','single','previous','poseMaxSun']:
        e.paired([(a,y) for a,y,j in data],k)
    if not real:
        angles(data)
        for i in range(2):e.show(['clear','occluded'][i],{k:v[i::2] for k,v in pooled.items()})
        return
    for m,(a,y,j) in zip(tags,data):
        e.show(m,a)
        assert int(a['sky'][:,0].sum())=={15:113,16:93,17:299}[m]
        assert int(a['previous'][:,0].sum())=={15:126,16:86,17:297}[m]
    a,y,_=data[0]
    res={'sky':a['sky'],'full':a['full']}
    for r in (10,30,50):
        t=f'15_{r}'
        with np.load('joint15.npz') as b,np.load(f'joint{t}.npz') as q:
            for key in ('pose','vis','pixels'):assert np.array_equal(b[key],q[key])
        res[t]=evaluate(t,cfg)[0]['full']
        e.paired([(res,y)],t)
    e.show('resolution',res)

if __name__=='__main__':
    if sys.argv[1:]==['fit']:train()
    else:verify()
    report(False)
    if not sys.argv[1:]:report(True)
