"""Two results that the frozen rescore.py leaves out, added after the freeze. No setting is fitted.  python posthoc.py INPUTS old|new
The first geographic pose graph (../geograph) with repeated image matches, and the contrast study's 180 degree control with the weights of the aligned model."""
import os,sys,csv,json
import numpy as np
from pathlib import Path
from contextlib import chdir
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;IN=Path(sys.argv[1]).resolve();TAG=sys.argv[2];sys.argv=sys.argv[:1];MS=(15,16,17);real=np.load;SWAP={};ROWS=[]
np.load=lambda p,*a,**k:SWAP[str(p)] if isinstance(SWAP.get(str(p)),dict) else real(SWAP.get(str(p),p),*a,**k)
def add(study,method,m,z,y):
    for i,(v,t) in enumerate(zip(np.asarray(z,float),y)):
        lp=v-np.logaddexp.reduce(v);p=np.exp(lp);pred=int(v.argmax()) if (v==v.max()).sum()==1 else -1;ROWS.append(dict(study=study,unit='panorama',method=method,focal=TAG,mission=m,item=i,station=int(t),pred=pred,hit=int(pred==t),bits=round(float(-lp[t]/np.log(2)),6),brier=round(float(p@p+1-2*p[t]),6)))
sys.path.insert(0,str(ROOT/'geograph'))
with chdir(ROOT/'geograph'):
    import data as D
    from evaluate_graph import predict
    cfg=json.load(open('config.json'));load=D.opt.load
    for m in MS:
        a=real(IN/TAG/f'marginal_raw/input_bundle{m}.npz');q=real(IN/TAG/f'marginal_raw/input{m}.npz');pix=real(ROOT/f'spectral/links{m}.npz')['pixels']
        SWAP[f'../pivot_ba/tracks{m}.npz']={**{k:a[k] for k in a.files if k.startswith('arr_')},'pixels':pix};SWAP['../multibase/overlap.npz']={str(m):a['match']}
        bank=real(ROOT/f'adjustment/proposals{m}.npz')['bank'];w=np.exp(-np.arange(-4,5)**2/2);T=sum(h*np.roll(bank,i,axis=-1) for i,h in zip(range(-4,5),w/w.sum()))
        with chdir(ROOT/'adjustment'):groups=load(m)[0]
        D.opt.load=lambda m_:(groups,q['edge'],q['f'],{},a['A']/np.array([500,2,500,500]),T.reshape(-1,3600))
        r=D.make(m);D.opt.load=load;z,_,_,_=predict(m,r,cfg);add('geograph','first pose graph',m,z['full'],r[-1]);add('geograph','one message pass',m,z['single'],r[-1])
SWAP.clear()
for m in MS:SWAP[f'../marginal/input{m}.npz']=str(IN/TAG/f'marginal/input{m}.npz')
sys.path.insert(0,str(ROOT/'contrast'))
with chdir(ROOT/'contrast'):
    import compare as K
    cfg=json.load(open('config.json'));a,b,t=cfg['best']['terrain_shared']
    for m in MS:
        P,F,g,y=K.inputs(m)
        for name,ab,x in K.cues(P,F,cfg['std']):
            if name=='terrain_rotated' and ab==(a,b):add('contrast','terrain head, heading reversed, aligned weights',m,K.pool(x,g)*t,y)
with open(HERE/f'data/posthoc_{TAG}.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=ROWS[0]);w.writeheader();w.writerows(ROWS)
T={}
for r in ROWS:T.setdefault((r['study'],r['method']),{}).setdefault(r['mission'],[]).append(r['hit'])
for k,v in T.items():print('%-10s %-50s'%k,' '.join('%d/%d'%(sum(v[m]),len(v[m])) for m in MS),sum(map(sum,v.values())))
