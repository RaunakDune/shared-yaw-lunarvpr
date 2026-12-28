"""Scores of every method from the tables of both.py and heading.py.
terrain      matcher of ../hidden_ground        descriptor   tuned SALAD, any old photograph        images   tuned SALAD under one heading (heading.py)
separate     terrain + images, added after each has searched alone                 joint    images inside the search of the terrain matcher (both.py)
Lists: all    every place has old photographs         half    a random half of the places has         gone    every place but the right one has
A place without old photographs has the likelihood ratio one. Every method is a sum of its parts with factors fitted on calibration ground."""
import json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;LISTS=('all','half','gone');PARTS=dict(terrain=['T'],descriptor=['D'],images=['I'],separate=['T','I'],joint=['B'])
def masks(key,n):t=np.array([s for b,s in key]);return dict(all=np.ones((len(t),n),bool),half=np.array([np.random.default_rng(872000+100*b+s).random(n)<.5 for b,s in key]),gone=np.arange(n)[None]!=t[:,None])
def surprise(s,t):l=s-np.logaddexp.reduce(s,1,keepdims=True);return -l[np.arange(len(t)),t]/np.log(2)
right=lambda s,t:(s.argmax(1)==t)&((s==s.max(1,keepdims=True)).sum(1)==1)
def load(F,facts,pairs,views,view,place=None,hot=0.,miss=0.):
    """Parts (cases, places), masks, right places and facts. view: a, b, c of heading.py. place: hot and miss of the runs that give the position."""
    from heading import Images
    Z=[np.load(HERE/f'data/both_{f}.npz') for f in F];a={k:np.concatenate([z[k] for z in Z]) for k in Z[0].files if k!='score'};S=np.concatenate([z['score'] for z in Z])
    def take(m,h=0.,e=0.):k=(a['views']==views)&(a['method']==m)&(a['have']=='all')&((np.abs(a['hot']-h)<1e-6)&(np.abs(a['miss']-e)<1e-6)&(a['view']>0) if m!='terrain' else True);i=np.flatnonzero(k);return i[np.lexsort((a['site'][i],a['block'][i]))]
    T,B=take('terrain'),take('both',hot,miss);key=[(int(b),int(s)) for b,s in zip(a['block'][T],a['site'][T])];assert len(T)==len(B)==len(set(key)) and all((int(b),int(s))==k for b,s,k in zip(a['block'][B],a['site'][B],key));I=Images(facts,pairs,views);o=[I.key.index(k) for k in key];X=dict(T=S[T],B=S[B],D=I.free()[o],I=I.shared(*view)[o]);info={k:a[k][T] for k in ('distance','kind','sun','frames','groups')};info.update(key=key,terrain=a['error'][T],joint=a['error'][B])
    if place:
        k=take('both',*place)
        if len(k)==len(T):info['joint']=a['error'][k]
    return X,masks(key,S.shape[1]),a['site'][T],info
def combine(X,M,method,p):
    s=0
    for q in PARTS[method]:s=s+(p['T']*X['T'] if q=='T' else p['B']*np.where(M,X['B'],X['T']) if q=='B' else p['I']*np.where(M,X['I'],0.) if q=='I' else np.where(M,p['D']*(X['D']-p['zero']),0.))
    return s
def fit(X,M,t,method):
    """Factors with the smallest mean log loss over the three lists. Factors stay positive."""
    from scipy.optimize import minimize
    names=PARTS[method]+(['zero'] if method=='descriptor' else []);full=lambda v:{n:float(np.exp(x)) if n!='zero' else float(x) for n,x in zip(names,v)};f=lambda v:np.mean([surprise(combine(X,M[w],method,full(v)),t).mean() for w in LISTS]);r=min((minimize(f,[np.log({'D':d,'T':.5,'B':.5,'I':1.}[n]) if n!='zero' else float(np.median(X['D'])) for n in names],method='Nelder-Mead',options=dict(maxiter=4000,xatol=1e-4,fatol=1e-6)) for d in (15.,45.)),key=lambda r:r.fun);return full(r.x),float(r.fun)
