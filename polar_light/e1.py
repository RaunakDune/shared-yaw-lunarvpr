"""Diagnosis 1: which part of the tuned weights hurts on the laboratory pictures, how much of it is kept, picture size.   python e1.py"""
from nets_pl import *
import json,time
B=Bank();L=lab();out=[];t0=time.time()
S={m:places(G2/f'data_{m}',['701','704','711','713','741','743','751','753']) for m in ('documents','panorama')}
print('read',round(time.time()-t0),flush=True)
def row(tag,net,side,sim=True):
    r=lab_score([lab_describe(net,L,side)]);x=dict(tag=tag,side=side,light=r['light'].mean(1).tolist(),other=r['side'].mean(1).tolist())
    if sim:x.update({m:float(sim_score(net,P,side).mean()) for m,P in S.items()})
    out.append(x);f=lambda k:100*np.mean(np.array(x[k])[ROCKY]);g=lambda k:100*np.mean(np.delete(np.array(x[k]),ROCKY))
    print('%-22s %d  light %3.0f (rocks %3.0f, none %3.0f)  side %3.0f (rocks %3.0f, none %3.0f)'%(tag,side,100*np.mean(x['light']),f('light'),g('light'),100*np.mean(x['other']),f('other'),g('other')),*['%s %3.0f'%(m,100*x[m]) for m in S if sim],round(time.time()-t0),flush=True);json.dump(out,open('data/e1.json','w'))
for s in (224,322,448):row('pub',B.mix('pub',0),s)
for n in ('ft2','A','C'):
    for s in (224,322):row(n,B.mix(n,1),s)
for n in ('ft2','C'):
    for a in (.25,.5,.75):row(f'{n} x {a}',B.mix(n,a),322)
    for p in ('agg','bb'):row(f'{n} only {p}',B.mix(n,1,p),322)
