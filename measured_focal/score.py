"""Station scores with the frozen filter and solvers of ../camera_offset. No setting is fitted here.  python score.py known|new
known  the 52 panoramas scored before, with the scan and the magazine focal length      new  the film that was never scored"""
import os,sys,json,csv
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent;CO=Path(os.environ.get('CAMERA_OFFSET',HERE.parent/'camera_offset')).resolve();sys.path.insert(0,str(CO))
import test as T
from pipeline import controls,encode
from multiprocessing import Pool
DATA=HERE/'data';ROOT=CO.parent
def proposals(run,bank,edge,f):
    """Three best skyline attitudes per view and candidate, as in the earlier studies."""
    P=np.zeros((len(edge),len(bank),3,4),'f')
    for i in np.flatnonzero(edge[:,:,1].mean(1)>=.1):
        r=run(bank,edge[i:i+1],float(f[i]));sc=r[...,0].copy()
        for k in range(3):top=sc.argmax(2);t=np.take_along_axis(r,top[:,:,None,None],axis=2)[:,:,0];P[i,:,k]=np.stack([t[...,0],top*.5,t[...,1],t[...,2]],2)[0];np.put_along_axis(sc,(top[:,:,None]+np.arange(-14,15))%720,-np.inf,axis=2)
    return P
def row(d,k,i,b,bank,station,run,name):
    n=int(d['lengths'][i]);keys=np.rint(np.arange(6)*n/6).astype(int);ix=d['order'][b[i]:b[i+1]][keys];E=d['edge'][ix];f=d[f'f_{k}'][ix];L=d[f'{k}_L{i}'];N=d[f'{k}_N{i}']
    q=dict(block=name,group=i,station=station,texture=0,sun=-1,arm=0,keys=keys,edge=E,f=f,V=E[:,:,1].mean(1)>=.1,P=proposals(run,bank,E,f),C=None,G=None)
    return bank,dict(rot=[dict(q,L=L,raw=L)],off=[dict(q,L=encode(N,d[f'{k}_g{i}'][0]),raw=N[:,:13])])
def known(kinds=('scan','magazine')):
    J=[]
    for m in (15,16,17):
        path=ROOT/('TerrainPose' if m==15 else f'apollo{m}');h=np.load(path/'maps.npz')['merged' if m==15 else 'regional'][:,:,0].astype('d');y=np.load(ROOT/f'inverse/prior{m}.npz')['y'];d=np.load(DATA/f'film_known{m}.npz');b=np.r_[0,np.cumsum(d['lengths'])]
        for k in kinds:
            for i in range(len(y)):J.append((dict(part='known',mission=m,panorama=i,focal=k,candidates=len(h)),row(d,k,i,b,h,int(y[i]),RUN,m)))
    return J
def new():
    P=json.loads((HERE/'panoramas.json').read_text());M=np.load(HERE/'maps.npz');d=np.load(DATA/'film_new.npz');b=np.r_[0,np.cumsum(d['lengths'])];J=[];rng=np.random.default_rng(5512)
    for i,p in enumerate(P):
        m=p['mission'];names=[str(x) for x in M[f'name{m}']];bank=M[f'bank{m}'].astype('d')
        for part,S in p['candidates'].items():
            S=[S[j] for j in rng.permutation(len(S))];h=bank[[names.index(s) for s in S]];J.append((dict(part=part,mission=m,panorama=i,focal='scan',candidates=len(S)),row(d,'scan',i,b,h,S.index(p['station']),RUN,m)))
    return J
def go(i):T.inputs=lambda *_:JOBS[i][1];return T.job((JOBS[i][0]['mission'],'x',0))
if __name__=='__main__':
    RUN=T.solver();tag=sys.argv[1];JOBS=new() if tag=='new' else known(sys.argv[2:] or ('scan','magazine'));tag+=''.join('_'+a for a in sys.argv[2:])
    with Pool(int(os.environ.get('P','30'))) as p:x=p.map(go,range(len(JOBS)),chunksize=1)
    k=list(x[0]['z']);S=max(j[0]['candidates'] for j in JOBS);z=np.full((len(x),len(k),S),np.nan)
    for i,v in enumerate(x):
        for a,n in enumerate(k):z[i,a,:len(v['z'][n])]=v['z'][n]
    np.savez_compressed(DATA/f'scores_{tag}.npz',z=z,method=k,station=[v['station'] for v in x],views=[v['views'] for v in x],connected=[v['connected'] for v in x],**{a:np.array([j[0][a] for j in JOBS]) for a in JOBS[0][0]});print(tag,len(x),'scored')
