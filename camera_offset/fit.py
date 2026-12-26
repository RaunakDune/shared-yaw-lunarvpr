"""Filter and control settings for both kinds of link, by station log loss on simulation.
   python fit.py cache      view-score lattices and link posteriors
   python fit.py            coordinate descent on the training blocks, multiplier and safety share on the calibration blocks"""
from pipeline import *
from multiprocessing import Pool
import time
GRIDS={'b':[.5,1.,2.,3.,4.],'c':[12.,16.,20.,24.,28.],'sy':[.1,.2,.4,.8,1.6],'st':[.05,.1,.2,.4,.8]}
A=[.0625,.088,.125,.177,.25,.354,.5,.707,1.,1.414,2.];EPSILON=[0.,.005,.01,.02,.04,.08,.16]
X=['w','fail','cw','cs','U']
def lat(a):
    m,arm,i=a;bank,rows=simulated(m,arm,'rot');pr,f=scores(bank,rows[i]);np.savez(CACHE/f'{m}_{arm}_{i}.npz',pr=pr,f=f)
def post(a):
    m,arm,kind=a;use(kind);o={}
    for i,r in enumerate(simulated(m,arm,kind)[1]):
        for mode in ['single','dense','perfect']:
            for x,v in zip(X,motion(r,mode)):o[f'{i}_{mode}_{x}']=v
    np.savez(CACHE/f'post_{kind}_{m}_{arm}.npz',**o)
def one(a):
    m,arm,i,kind,mode,q=a;d=np.load(CACHE/f'{m}_{arm}_{i}.npz');pr,f=d['pr'],d['f']
    if not len(f):return np.zeros(8)
    p=np.load(CACHE/f'post_{kind}_{m}_{arm}.npz');return evidence(pr,emission(pr,f,q['b'],(q['sy'],q['st'],2*q['st'])),np.exp(q['b']*(q['c']-32)),tuple(p[f'{i}_{mode}_{x}'] for x in X))
def jobs(blocks):return [(m,arm,i) for m in blocks for arm in (0,1) for i in range(16)]
def logp(z,eps=0.):
    # A share eps of sweeps is assumed to carry no information, whatever the views say. It bounds the cost of a confident error.
    p=np.exp(z-z.max());p/=p.sum();return np.log((1-eps)*p+eps/len(p))
def bits(Z,t,a=1.,eps=0.):return float(np.mean([-logp(a*z,eps)[y] for z,y in zip(Z,t)])/np.log(2))
def calibrate(Z,t):
    v,a,e=min((bits(Z,t,a,e),a,e) for a in A for e in EPSILON);return dict(a=a,eps=e,cal_bits=v)
def controls_(a):
    m,arm=a;o=[]
    for (bank,R),(_,F) in [(simulated(m,arm,'rot'),simulated(m,arm,'off'))]:
        for r,s in zip(R,F):
            x={}
            for name,q,mode in [('sky',r,'single'),('rot',plain(r),'dense'),('off',plain(s),'dense')]:
                if r['V'].any():p,c=controls.soft_cost(q,mode);x[name]=np.array([[study.score(p,c,b,w) for w in WG] for b in BG])
                else:x[name]=np.zeros((len(BG),len(WG),8))
                x['r'+name]=rigid(q,mode,bank)
            o.append(x)
    return o
BG=[.5,1.,1.5,2.,3.,4.,6.];WG=[0.,.5,1.,2.,4.,8.,16.]
if __name__=='__main__':
    CACHE.mkdir(exist_ok=True)
    with Pool(int(os.environ.get('P','30'))) as p:
        if sys.argv[1:]==['cache']:
            p.map(lat,jobs(TRAIN+CAL),chunksize=2);p.map(post,[(m,a,k) for m in TRAIN+CAL for a in (0,1) for k in KINDS],chunksize=1);print('cached');sys.exit()
        J=jobs(TRAIN);t=np.array([i//2 for *_,i in J]);Jc=jobs(CAL);tc=np.array([i//2 for *_,i in Jc]);out={};log=[]
        def run(js,kind,mode,q):return np.array(p.map(one,[(*j,kind,mode,q) for j in js],chunksize=1))
        for name,kind,mode in [('none','rot','single'),('rot','rot','dense'),('off','off','dense')]:
            q=dict(b=2.,c=20.,sy=.2,st=.1);seen={}
            def val(q):
                k=tuple(q.values())
                if k not in seen:
                    s=time.time();z=run(J,kind,mode,q);seen[k]=bits(z,t);log.append([name,q,seen[k]]);h=z.argmax(1)==t;print(name,q,round(seen[k],4),'hits fixed %d moving %d of 128'%tuple(h[[j[1]==a for j in J]].sum() for a in (0,1)),round(time.time()-s),'s',flush=True)
                return seen[k]
            v=val(q)
            for _ in range(3):
                old=dict(q)
                for key in ('b','c','sy','st'):
                    for step in (-1,1):
                        while 0<=(k:=GRIDS[key].index(q[key])+step)<len(GRIDS[key]):
                            n={**q,key:GRIDS[key][k]};u=val(n)
                            if u<v:q,v=n,u
                            else:break
                if q==old:break
            z=run(Jc,kind,mode,q);out['filter_'+name]=dict(q,train_bits=v,**calibrate(z,tc));print(name,out['filter_'+name],flush=True)
        R=p.map(controls_,[(m,a) for m in TRAIN+CAL for a in (0,1)],chunksize=1);T=[x for r in R[:2*len(TRAIN)] for x in r];C=[x for r in R[2*len(TRAIN):] for x in r]
        for name in ('sky','rot','off'):
            v,i,j=min((bits([x[name][i,j] for x in T],t),i,j) for i in range(len(BG)) for j in (range(len(WG)) if name!='sky' else [0]))
            out['soft_'+name]=dict(b=BG[i],w=WG[j],train_bits=v,**calibrate([x[name][i,j] for x in C],tc));print('soft',name,out['soft_'+name],flush=True)
            v,i=min((bits([x['r'+name][i] for x in T],t,6**-.5),i) for i in range(5));out['rigid_'+name]=dict(i=i,train_bits=v,**calibrate([x['r'+name][i] for x in C],tc));print('rigid',name,out['rigid_'+name],flush=True)
    (HERE/'fit_log.json').write_text(json.dumps(log));(HERE/'config.json').write_text(json.dumps(out,indent=1))
