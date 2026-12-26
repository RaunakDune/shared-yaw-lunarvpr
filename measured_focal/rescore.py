"""Repeat the station scoring of the earlier studies on new image inputs. Fitted weights are read from each study and nothing is fitted.  python rescore.py INPUTS old|new
INPUTS/TAG/marginal, marginal_raw and dense come from tree.sh. Writes data/decisions_TAG.csv, one row per study, method and photograph or panorama."""
import os,sys,csv,json,shutil
import numpy as np
from pathlib import Path
from contextlib import chdir
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;IN=Path(sys.argv[1]).resolve();TAG=sys.argv[2];sys.argv=sys.argv[:1];MS=(15,16,17);FOC=np.load(HERE/'focal.npz');KIND=dict(old='old',new='scan')[TAG]
real_load=np.load;SWAP={}
def load(p,*a,**k):return real_load(SWAP.get(str(p).replace('\\','/'),p),*a,**k)
np.load=load;ROWS=[];ARCH={}
def groups_of(m):
    lab=real_load(ROOT/('TerrainPose/labels.npz' if m==15 else f'apollo{m}/validation.npz'));return [g[np.argsort(lab['frame'][g])] for g in (np.flatnonzero(lab['pan']==p) for p in np.unique(lab['pan']))]
def truth(m):return real_load(ROOT/f'inverse/prior{m}.npz')['y']
def add(study,unit,method,m,z,y,missing=None):
    """Unique top score wins. Bits and Brier score are given where the study defines z as logits."""
    ARCH[f'{study}|{method}|{m}']=np.asarray(z,float)
    for i,(v,t) in enumerate(zip(np.asarray(z,float),y)):
        lp=v-np.logaddexp.reduce(v);p=np.exp(lp);u=(v==v.max()).sum()==1 and not (missing is not None and missing[i]);pred=int(v.argmax()) if u else -1
        ROWS.append(dict(study=study,unit=unit,method=method,focal=TAG,mission=m,item=i,station=int(t),pred=pred,hit=int(pred==t),bits=round(float(-lp[t]/np.log(2)),6),brier=round(float(p@p+1-2*p[t]),6)))
# 1 single photographs
d=real_load(HERE/f"data/photos_{KIND}.npz")
for m in MS:
    for a in ('processed','best'):add('photographs','photograph',a,m,d[f'{a}{m}'],d[f'truth{m}'],d[f'vis_{a}{m}']<.1)
# 2 and 3 masked and unmasked panoramas
sys.path.insert(0,str(ROOT/'marginal'))
with chdir(ROOT/'marginal'):
    import chain as C
    cfg=json.load(open('config.json'));had=Path('work').exists()
    for kind,folder in (('masked','marginal'),('unmasked','marginal_raw')):
        for m in MS:
            src=IN/TAG/folder;SWAP[f'input_bundle{m}.npz']=str(src/f'input_bundle{m}.npz');q=real_load(src/f'input{m}.npz');g=groups_of(m);y=C.p.labels(m,g);assert (y==truth(m)).all()
            v=C.prepare(q,g)
            for k in ('sky','independent','full'):add(f'panoramas_{kind}','panorama',dict(sky='attitude, skyline only',independent='attitude, no rotations',full='attitude model')[k],m,C.predict(v,cfg[k],k),y)
            z,_=C.bundle(m,q,g,y)
            for k,n in (('pivot','independent pivot'),('graph','pose graph'),('bundle','robust bundle')):add(f'panoramas_{kind}','panorama',n,m,z[k],y)
    if not had:shutil.rmtree('work',ignore_errors=True)
# 4 learned features with the skyline verifier, and dense learned correspondence
for m in MS:SWAP[f'../marginal/input{m}.npz']=str(IN/TAG/f'marginal/input{m}.npz');SWAP[f'scores{m}.npz']=str(HERE/f'data/dense_{TAG}{m}.npz');SWAP[f'../multiscale/ms{m}.npz']=str(IN/TAG/f'dense/ms{m}.npz');SWAP[f'evidence{m}.npz']=str(IN/TAG/f'dense/evidence{m}.npz')
sys.path.insert(0,str(ROOT/'contrast'))
with chdir(ROOT/'contrast'):
    import compare as K
    cfg=json.load(open('config.json'));names=dict(sky='skyline only',dino_shared='DINOv2 CLS',mean_shared='DINOv2 mean patch',netvlad_shared='NetVLAD',plain_shared='ordered head',terrain_shared='terrain head',terrain_free='terrain head, separate headings',terrain_rotated='terrain head, heading reversed')
    for m in MS:
        P,F,g,y=K.inputs(m)
        for name,ab,x in K.cues(P,F,cfg['std']):
            for key,(a,b,t) in cfg['best'].items():
                if key==name and (a,b)==ab and key in names:
                    add('contrast','panorama',names[key],m,K.pool(x,g)*t,y);s=np.empty(len(x),int)
                    for ids,v in zip(g,y):s[ids]=v
                    add('contrast_photographs','photograph',names[key],m,x*t,s)
sys.path.insert(0,str(ROOT/'dense_learning'))
import importlib.util as U
def module(name,path):s=U.spec_from_file_location(name,path);v=U.module_from_spec(s);sys.modules[name]=v;s.loader.exec_module(v);return v
with chdir(ROOT/'dense_learning'):
    S=module('dl_study',ROOT/'dense_learning/study.py');cfg=json.load(open('config.json'))
    for m in MS:
        q=S.signals(m)
        for k,n in (('sky','skyline only'),('render','full rendering model')):add('dense_learning','panorama',n,m,S.scores(q,cfg[k]['head'],cfg[k]['weights'])[1],q[3])
# 5 single photographs and twelve views with shared position and light
with chdir(ROOT/'dense'):
    E=module('evaluate',ROOT/'dense/evaluate.py');cfg=json.load(open('fit.json'))
    for m in MS:
        x,y,_=E.load(m);x=np.clip(x/cfg['scale'],-5,5)
        for k,n in (('sky','skyline'),('full','skyline, ridges, rims and light')):add('dense','photograph',n,m,x[:,:,0]@cfg['weights'][k],y)
sys.path.insert(0,str(ROOT/'panorama'))
with chdir(ROOT/'panorama'):
    Q=module('sequence',ROOT/'panorama/sequence.py');Q.verify=lambda:None;match=Q.match;cal=json.load(open('calibration.json'))
    for m in MS:
        Q.match=lambda edge,f,T:match(edge,FOC[f'{KIND}{m}'].astype(float),T);r,y=Q.batches(m)
        for j,n in enumerate(Q.methods):
            if n in ('sky','vector','pool','free','position','full'):add('panorama_twelve','panorama',dict(sky='skyline score sum',vector='horizon vector',pool='sum of best-light frame scores',free='independent offsets and lights',position='shared position',full='shared position and Sun')[n],m,r[12][:,j]*cal['12'][j],y)
# 6 Shared-Yaw on DESPINA renders
d=real_load(HERE/f'data/despina_{KIND}.npz');names=sorted(set(d['refstation'].astype(str)));y=[names.index(s) for s in d['station'].astype(str)]
for k in d.files:
    if k in ('station','refstation','pan') or k.split('_')[1] not in ('global','corrected'):continue
    for i,(v,t) in enumerate(zip(d[k],y)):p=names.index(str(d['refstation'][v.argmax()]));ROWS.append(dict(study='despina',unit='photograph',method=k,focal=TAG,mission=15,item=i,station=t,pred=p,hit=int(p==t),bits='',brier=''))
with open(HERE/f'data/decisions_{TAG}.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=ROWS[0]);w.writeheader();w.writerows(ROWS)
np.savez_compressed(HERE/f'data/logits_{TAG}.npz',**{k:v.astype('f4') for k,v in ARCH.items()})
T={}
for r in ROWS:T.setdefault((r['study'],r['method']),{}).setdefault(r['mission'],[]).append(r['hit'])
for k,v in T.items():print('%-22s %-34s'%k,' '.join('%3d/%d'%(sum(v[m]),len(v[m])) for m in sorted(v)),'total %d/%d'%(sum(map(sum,v.values())),sum(map(len,v.values()))))
