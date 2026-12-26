"""Station parameters by log loss on the training blocks, output multipliers on the calibration blocks.
   python fit.py CACHE OUT.json"""
from model import *
from multiprocessing import Pool
import time
TRAIN=[101,102,103,104,105,106,107,108];CAL=[121,122,123,124]
GRID_={'b':[.125,.25,.5,1.,2.,3.,4.,6.],'c':[8.,12.,16.,20.,24.,28.],'sy':[.1,.2,.4,.8,1.6],'st':[.05,.1,.2,.4,.8]}
def links_for(m,arm,i,mode):
    d=np.load(CACHE/f'links_{m}_{arm}.npz');k=f'{i}_{mode}_';return tuple(d[k+x] for x in ['w','fail','cw','cs','U'])
def prepare_links(a):
    m,arm=a;_,rows=simulated(m,arm);o={}
    for i,r in enumerate(rows):
        for mode in ['single','dense','fusion','perfect']:
            for x,v in zip(['w','fail','cw','cs','U'],motion(r,mode)):o[f'{i}_{mode}_{x}']=v
    np.savez(CACHE/f'links_{m}_{arm}.npz',**o)
def one(a):
    m,arm,i,modes,q=a;d=np.load(CACHE/f'{m}_{arm}_{i}.npz');pr,f=d['pr'],d['f']
    if not len(f):return [np.zeros(8) for _ in modes]
    E=emission(pr,f,q['b'],(q['sy'],q['st'],2*q['st']))
    return [evidence(pr,E,np.exp(q['b']*(q['c']-32)),links_for(m,arm,i,k)) for k in modes]
def run(pool,blocks,modes,q,arms=(0,1)):
    jobs=[(m,arm,i,modes,q) for m in blocks for arm in arms for i in range(16)]
    z=pool.map(one,jobs,chunksize=1);t=np.array([i//2 for *_,i,_,_ in [(j[0],j[1],j[2],0,0) for j in jobs]])
    return np.array(z),t,np.array([j[:3] for j in jobs])
def loss(z,t,a=1.):return float(np.mean([[nats(a*x,y) for x in row] for row,y in zip(z,t)]))
def descend(pool,modes,start,log,name):
    q=dict(start);seen={}
    def val(p):
        k=tuple(p.values())
        if k not in seen:
            s=time.time();z,t,_=run(pool,TRAIN,modes,p);seen[k]=loss(z,t);print(name,p,round(seen[k],4),'hits',[int((x.argmax(1)==t).sum()) for x in z.transpose(1,0,2)],round(time.time()-s),'s',flush=True);log.append([name,p,seen[k]])
        return seen[k]
    best=val(q)
    for sweep in range(3):
        old=dict(q)
        for key in ['b','c','sy','st']:
            g=GRID_[key]
            for step in (-1,1):
                while True:
                    k=g.index(q[key])+step
                    if not 0<=k<len(g):break
                    p={**q,key:g[k]};v=val(p)
                    if v<best:best,q=v,p
                    else:break
        if q==old:break
    return q,best
A_GRID=[.0625,.088,.125,.177,.25,.354,.5,.707,1.,1.414,2.]
if __name__=='__main__':
    with Pool(int(os.environ.get('P','30'))) as pool:
        pool.map(prepare_links,[(m,k) for m in TRAIN+CAL for k in (0,1)],chunksize=1);print('links ready',flush=True)
        log=[];out={}
        for name,modes in [('linked',['dense','fusion']),('single',['single'])]:
            q,v=descend(pool,modes,dict(b=2.,c=20.,sy=.2,st=.1),log,name)
            z,t,_=run(pool,CAL,modes,q);a=min(A_GRID,key=lambda a:loss(z,t,a))
            out[name]=dict(q,a=a,train_bits=v,cal_bits=loss(z,t,a),cal_grid=[[x,loss(z,t,x)] for x in A_GRID]);print(name,out[name],flush=True)
        Path(sys.argv[1]).write_text(json.dumps(dict(params=out,log=log),indent=1))
