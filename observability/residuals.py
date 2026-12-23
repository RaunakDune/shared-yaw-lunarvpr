"""Post hoc diagnostic only. Give the alignment the correct station."""
from evaluate import inputs, reconstruct
from channel import *

def queries(m):
    if m in test:
        d=np.load(f'../neighborhoods/block{m}.npz')
        for y,x in zip(d['y'],d['query_sky']):
            yield int(y),np.arange(48),x.reshape(48,10).mean(1)
    else:
        data,_=inputs(m)
        groups,E,f=data[:3]
        L=np.load(f'../marginal/input{m}.npz')['L']
        for y,ids in zip(np.load(f'../inverse/prior{m}.npz')['y'],groups):
            _,a,g=max(reconstruct(ids,L,E,f),key=lambda r:r[2].sum())
            cnt=g.reshape(72,10).sum(1)
            ix=np.where(cnt>=3)[0]
            x=(a*g).reshape(72,10).sum(1)[ix]/cnt[ix]
            yield int(y),ix,x

def run():
    rows=[]
    for m in test+missions:
        H=bank(m)
        for j,(y,ix,x) in enumerate(queries(m)):
            M,W=make(H[y:y+1],ix,2.)
            diff=x-M[0]@np.linalg.inv(W)
            bias=np.median(diff,axis=1)
            shape=np.median(abs(diff-bias[:,None]),axis=1)
            k=shape.argmin()
            rows.append(dict(region=m,group=j,bins=len(ix),bias=bias[k],shape=shape[k],
                             best_raw=np.median(abs(diff),axis=1).min()))
    save('residuals',rows)
    for regions in [test,[15],[16],[17],missions]:
        ds=[r for r in rows if r['region'] in regions]
        print(regions,len(ds),np.median([[r[k] for k in ('bins','bias','shape','best_raw')] for r in ds],0))

if __name__=='__main__':run()
