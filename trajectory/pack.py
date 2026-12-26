import sys,os
from contextlib import chdir
from pathlib import Path
import numpy as np,json
sys.path.insert(0,'../persistent')
from study import prepare,motion,score,chain,gather
c=json.load(open('../persistent/config.json'))
def inputs(m):
    with chdir('../persistent'):
        if m<7 or m>=15:rows=[r for r in gather(m) if not r['texture']]
        else:rows=[]
    if m>=15:
        path='../TerrainPose' if m==15 else f'../apollo{m}'
        h=np.load(path+'/maps.npz')['merged' if m==15 else 'regional'][:,:,0]
        lab=np.load(path+('/labels.npz' if m==15 else '/validation.npz'))
        d=np.load(f'../marginal/input{m}.npz')
        for r,p in zip(rows,np.unique(lab['pan'])):
            g=np.flatnonzero(lab['pan']==p)
            ix=g[np.argsort(lab['frame'][g])][r['keys']]
            r.update(edge=d['edge'][ix],f=d['f'][ix])
    else:
        root='../persistent/' if m<7 else ''
        h=np.load(root+f'bank{m}.npz')['bank']
        P=np.load(root+f'pose{m}.npz')['P']
        if m>=7:
            from tracker import integrate
            for j in range(8):
                for l in range(3):
                    d=np.load(f'obs{m}_{j}_{l}.npz')
                    C=d['C']
                    rows.append(dict(group=3*j+l,station=j,sun=float(d['sun'][1]),keys=np.arange(0,24,4),
                             P=P[j,l,0],C=C,G=integrate(C,7711+100*m+j),L=d['L0']))
        for r in rows:
            j,l=divmod(r['group'],P.shape[1])
            r.update(edge=np.load(root+f'obs{m}_{j}_{l}.npz')['edge'][0],f=np.full(6,256/np.tan(np.deg2rad(24.5))))
    for r in rows:r['V']=r['edge'][:,:,1].mean(1)>=.1
    return h,rows

def pack(m,mode):
    h,rows=inputs(m)
    out=dict(bank=h)
    meta=[]
    for r in map(prepare,rows):
        T,ok,*_=chain(r,mode,c['alpha'],c['gate'])
        groups=[]
        for i in r['idx']:
            if not groups or not all(ok[groups[-1][-1]:i]):groups.append([])
            groups[-1].append(i)
        keys=[]
        for seq in groups:
            rays=[]
            for i in seq:
                y,w=r['edge'][i].astype(float).T
                X=np.stack([18+5*np.arange(96)-255.5,255.5-y,np.full(96,r['f'][i])],1)
                X=X/np.linalg.norm(X,axis=1)[:,None]@(T[seq[0]].T@T[i]).T
                a=np.r_[np.zeros(4),w[4:]*w[:-4]]
                rays.append(np.c_[X,w/w.sum(),a/(a.sum()+1e-9)])
            k=str(r['group'])+'_'+str(seq[0])
            out[k]=np.vstack(rays);keys.append(k)
        z=score(r,motion(r,mode,c)[0],c['b'],c['w'])
        meta.append(dict(group=r['group'],station=r['station'],sun=r['sun'],keys=keys,old=z.tolist()))
    tag=str(m)+mode
    np.savez_compressed('rays'+tag+'.npz',**out)
    Path('meta'+tag+'.json').write_text(json.dumps(meta))
if __name__=='__main__':
    for m in map(int,sys.argv[2:]):pack(m,sys.argv[1])
