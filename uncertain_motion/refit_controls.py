"""Refit the previous soft solver, the rigid trajectory and the independent integral on the new training and calibration blocks.
   python fitold.py OUT.json"""
from controls import *
from fit import TRAIN,CAL,A_GRID,loss
from multiprocessing import Pool
B=[.25,.5,1.,1.5,2.,3.,4.,6.];WG=[0.,.5,1.,2.,4.,8.,16.]
def one(a):
    m,arm=a;bank,rows=simulated(m,arm);o=[]
    for r in rows:
        x={}
        for mode in ['single','dense','fusion']:
            if r['V'].any():p,c=soft_cost(r,mode);x[mode]=np.array([[study.score(p,c,b,w) for w in WG] for b in B])
            else:x[mode]=np.zeros((len(B),len(WG),8))
            x['r'+mode]=rigid(r,mode,bank)
        o.append(x)
    return o
if __name__=='__main__':
    with Pool(8) as p:res=p.map(one,[(m,k) for m in TRAIN+CAL for k in (0,1)],chunksize=1)
    t=np.repeat(np.arange(8),2);nT=len(TRAIN)*2;out={}
    def L(sel,modes,idx,a=1.):return float(np.mean([loss(np.stack([np.stack([x[k][idx] for k in modes]) for x in res[q]]),t,a) for q in sel]))
    T=range(nT);C=range(nT,len(res))
    for name,modes in [('soft',['dense','fusion']),('skyline',['single'])]:
        g=[(L(T,modes,(i,j)),B[i],WG[j]) for i in range(len(B)) for j in (range(len(WG)) if name=='soft' else [0])];v,b,w=min(g)
        idx=(B.index(b),WG.index(w));a=min(A_GRID,key=lambda a:L(C,modes,idx,a));out[name]=dict(b=b,w=w,a=a,train_bits=v,cal_bits=L(C,modes,idx,a),grid=g);print(name,{k:v for k,v in out[name].items() if k!='grid'})
    for name,modes in [('rigid',['rdense','rfusion']),('integral',['rsingle'])]:
        s=6**-.5;v,i=min((L(T,modes,i,s),i) for i in range(5));a=min(A_GRID,key=lambda a:L(C,modes,i,a));out[name]=dict(b=SCALES[i],i=i,a=a,train_bits=v,cal_bits=L(C,modes,i,a));print(name,out[name])
    # frozen previous settings for reference
    i,j=B.index(OLD['b']),WG.index(OLD['w']);print('previous frozen soft: train',round(L(T,['dense','fusion'],(i,j)),4),'cal',round(L(C,['dense','fusion'],(i,j)),4),'| skyline',round(L(T,['single'],(i,0)),4),round(L(C,['single'],(i,0)),4))
    for k in ['dense','fusion','rigid']:pass
    for name,cfg in RIGID.items():print('previous frozen',name,cfg,round(L(T,['r'+k for k in (['single'] if name=='single' else ['dense','fusion'])],cfg[0],cfg[1]),4),round(L(C,['r'+k for k in (['single'] if name=='single' else ['dense','fusion'])],cfg[0],cfg[1]),4))
    Path(sys.argv[1]).write_text(json.dumps(out,indent=1))
