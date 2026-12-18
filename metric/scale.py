"""Translation magnitude without using a station identity or center-to-center vector."""
from model import *

def estimate(x,y,env,m,width,seed):
    # x,y are independent world-ray estimates. With fixed rotations, corresponding
    # rays and the unknown translation are coplanar. Estimate direction up to sign.
    fit=np.random.default_rng(seed).permutation(len(x))%4!=0
    normal=np.cross(x[fit],y[fit])
    normals=b.unit(normal)
    w=np.ones(len(normal))
    for _ in range(5):
        axis=np.linalg.eigh((normals*w[:,None]).T@normals)[1][:,0]
        w=1/(1+(normals@axis/.08)**2)
    W,cos=hits(env[None],x[None],width)
    rho=cos[0,:,None]/distances(m)
    ranges=np.geomspace(.15,6000,54)
    span=np.r_[0,ranges,-ranges]
    def profile(inv,prob):
        # Score apparent direction, including cheirality through the signed vector.
        a=(x@axis)[:,None]
        t=span[:,None,None]*inv
        dot=(x*y).sum(1)[:,None]-t*(y@axis)[:,None]
        chord=np.maximum(0,2-2*dot/np.sqrt(np.maximum(1e-10,1-2*t*a+t*t)))
        z=np.log(.015+((1+chord/.012**2)**-1.5*prob).sum(2))
        k=z[:,fit].mean(1).argmax()
        return abs(span[k]),(z[k,~fit]-z[0,~fit]).mean()
    return *profile(rho,W[0]),*profile(np.maximum(-x[:,1:2]/1.6,0),1.)

def virtual(m,j,pts,C,truth,rot):
    rng=np.random.default_rng(98200+m*100+j)
    out=[]
    for span in (0,3,200,1200):
        # Controlled perturbation around parallel cameras. Pick the most overlapping frame.
        H=b.unit(truth[:,0]*[1,0,1])
        best=None
        for i in range(len(C)):
            x=b.unit(pts-C[i])@truth[i].T
            y=b.unit(pts-C[i]-span*H[i])@truth[i].T
            k=np.ones(len(x),bool)
            for a in [x,y]:k&=(abs(a[:,:2])<.444*a[:,2:]).all(1)
            if best is None or k.sum()>best[0]:best=k.sum(),i,x[k],y[k]
        count,i,x,y=best
        if count<14:continue
        x=b.unit(x+rng.normal(0,.0015,x.shape))@rot[i]
        y=b.unit(y+rng.normal(0,.0015,y.shape))@rot[i]@b.exp(rng.normal(0,.004,3))
        bad=rng.random(len(y))<.1
        y[bad]=y[bad][::-1]
        out.append((i,x,y,span))
    return out

def audit_pairs(m,groups,rots,cols,env,width):
    rows=np.load('../multibase/overlap.npz')[str(m)]
    lookup={int(f):(j,i) for j,G in enumerate(groups) for i,f in enumerate(G)}
    out=[]
    for a,b1 in np.unique(rows[:,:2].astype(int),axis=0):
        A=rows[(rows[:,0]==a)&(rows[:,1]==b1)]
        for i,k,X,Y in [(a,b1,A[:,2:5],A[:,5:]),(b1,a,A[:,5:],A[:,2:5])]:
            j,t=lookup[i];u,v=lookup[k]
            pair=estimate(X@rots[j][t],Y@rots[u][v],env[cols[j]],m,width,10000*i+k)
            out.append([m,j,t,u,v,len(A),*pair])
    return out
