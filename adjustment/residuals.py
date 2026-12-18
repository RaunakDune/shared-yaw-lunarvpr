"""Post-freeze negative control for in-sample reprojection errors."""
from experiment import *
from reconstruct import unit

def camera_residuals(m):
    data=opt.load(m)
    groups,E,f,links,A,T=data
    y=p.labels(m,groups)
    hp=json.loads(Path('config.json').read_text())['hyper']
    output=[]
    for ids,t in zip(groups,y):
        score,R,_=opt.solve_group(data,ids,{'upper':[hp]})
        z=next(iter(score.values()))+opt.prior
        k=z.argmax(1)
        win=z.max(1).argmax()
        a=next(iter(R.values()))[:,np.arange(len(k)),k]
        r=opt.rotations(a)
        q=E[ids]
        rays=unit(np.stack([np.broadcast_to(np.arange(96)*5+18-255.5,q.shape[:2]),
                            255.5-q[...,0],np.broadcast_to(f[ids,None],q.shape[:2])],2))
        v=rays[:,None]@r
        ok=(q[...,1]>.2)&(q[...,1].mean(1)[:,None]>=.1)
        ix=np.arctan2(v[...,0],v[...,2])*1800/np.pi
        el=np.rad2deg(np.arcsin(v[...,1].clip(-1,1)))
        resid=[]
        for j,b in enumerate(k):
            pred=np.interp(ix[:,j],np.arange(3600),T[5*j+b],period=3600)
            d=(el[:,j]-pred)[ok]
            resid.append([np.median(d),np.median(abs(d)),(abs(d)<1).mean()])
        residual=np.array(resid)
        wrong=np.arange(len(k))!=t
        output.append([*residual[t],*np.median(residual[wrong],axis=0),*residual[win]])
    return np.array(output)

if __name__=='__main__':
    verify()
    for m in [15,16,17]:
        out=camera_residuals(m)
        print(m,'median signed residual, median absolute, within one degree')
        print('true / median incorrect / winning station',np.round(np.median(out,axis=0).reshape(3,3),4))
