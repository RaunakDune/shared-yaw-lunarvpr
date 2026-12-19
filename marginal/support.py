"""Post hoc three-mode coverage and posterior uncertainty. No parameter selection."""
from chain import *

def posterior(u,cost):
    alpha=[u[0]]
    for i,c in enumerate(cost):
        alpha.append(u[i+1]+np.logaddexp.reduce(alpha[-1][:,None]-c,0))
    back=np.zeros_like(u)
    for i in reversed(range(len(cost))):
        back[i]=np.logaddexp.reduce((u[i+1]+back[i+1])[None,:]-cost[i],1)
    a=np.stack(alpha)+back
    return np.exp(a-np.logaddexp.reduce(a,1)[:,None])

def run(real):
    tag='apollo' if real else 'simulation'
    arch=np.load(tag+'.npz')
    coeff,lam,w=json.load(open('config.json'))['full']
    stats=[]
    for m in ([15,16,17] if real else [1,3,5,7]):
        d=dict(np.load(f'input{m}.npz'))
        rows=list(csv.DictReader(open(tag+'.csv')))
        rows=[r for r in rows if int(r['region'])==m]
        if real:
            lab=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
            groups=[]
            for j in np.unique(lab['pan']):
                ix=np.flatnonzero(lab['pan']==j)
                groups.append(ix[np.argsort(lab['frame'][ix])])
        else:
            groups=np.arange(144).reshape(12,12)
            truth=np.load(f'../panorama/pset{m}.npz')['truth'].reshape(144,-1)[:,0]
        inputs=prepare(d,groups)
        for j,(S,B,C,n) in enumerate(inputs):
            y=int(rows[j]['station'])
            ids=groups[j]
            u=coeff*(S[:,y]+w*B[:,y,:,0])
            v=posterior(u,coeff*lam*C[:,y])
            np.testing.assert_allclose(v.sum(1),1.,atol=1e-7)
            ok=d['edge'][ids,:,1].mean(1)>=.1
            on=np.any(C[:,y]>0,axis=(1,2))
            linked=np.r_[False,on]|np.r_[on,False]
            pick=v.argmax(1)
            z=np.c_[linked,pick!=0,v.max(1),1/(v*v).sum(1)]
            if not real:
                errors=np.abs((d['P'][ids,y,:,1]-truth[ids,None]+180)%360-180)
                z=np.c_[z,errors[:,0],errors[np.arange(len(ids)),pick],errors.min(1)]
            stats.append(z[ok])
    a=np.concatenate(stats)
    print(tag,'conditioned on labeled station')
    for x in (a,a[a[:,0]==1]):
        print('usable, changed mode, median max mass, median effective modes',len(x),int(x[:,1].sum()),np.median(x[:,2:4],0))
        if not real:
            print('within 5 degrees: top sky, posterior mode, any retained mode',np.sum(x[:,4:]<=5,0),
                  'median errors',np.round(np.median(x[:,4:],0),3))
if __name__=='__main__':
    verify()
    for real in (False,True):
        if not sys.argv[1:] or ('apollo' if real else 'simulation') in sys.argv[1:]:run(real)
