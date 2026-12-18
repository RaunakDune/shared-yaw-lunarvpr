"""Image-only camera registration and horizon estimation. No DEM input."""
import numpy as np

N=720
def unit(v):
    return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-12)

def project(a):
    u,_,v=np.linalg.svd(a)
    u[:,-1]*=np.linalg.det(u@v)
    return u@v

def components(ids,links):
    # A matched ray at i maps to its partner at j by right multiplication.
    graph={i:[] for i in ids}
    for i,j,n,err,*v in links:
        if i not in graph or j not in graph:continue
        r=np.array(v).reshape(3,3)
        wt=min(n,80)/(.001+err)
        graph[int(i)].append((int(j),r.T,wt))
        graph[int(j)].append((int(i),r,wt))
    left=set(ids)
    while left:
        root=min(left)
        R={root:np.eye(3)}
        left.remove(root)
        while True:
            frontier=[(w,i,j,r) for i in R for j,r,w in graph[i] if j in left]
            if not frontier:break
            w,i,j,r=max(frontier,key=lambda t:t[:3])
            R[j]=r@R[i]
            left.remove(j)
        # Robust chordal rotation averaging with one camera fixed.
        for _ in range(15):
            for i in R:
                if i==root:continue
                total=0
                for j,r,w in graph[i]:
                    v=r.T@R[j]
                    total+=v*w/(1+(np.linalg.norm(v-R[i])/.04)**2)
                R[i]=project(total)
        yield R

def profile(R,edge,f):
    rays=[];weights=[]
    for i,rot in R.items():
        v,w=edge[i].T
        if w.mean()<.1:continue
        rays.append(unit(np.c_[np.arange(96)*5+18-255.5,255.5-v,np.full(96,f[i])])@rot)
        weights.append(w)
    if not rays:return None
    rays=np.concatenate(rays)
    w=np.concatenate(weights)
    up=unit(sum((r[1] for r in R.values())))
    pole=up
    # Robust small-circle fit with a weak camera-up prior for partial arcs.
    for _ in range(8):
        h=rays@pole
        center=np.median(h[w>.08])
        a=w/(1+((h-center)/.1)**2)
        u=rays-np.average(rays,axis=0,weights=a)
        cov=(u.T*a)@u/a.sum()+.0004*(np.eye(3)-np.outer(up,up))
        pole=np.linalg.eigh(cov)[1][:,0]
        if pole@up<0:pole=-pole
    axis=np.eye(3)[np.argmin(abs(pole))]
    east=unit(np.cross(pole,axis))
    north=np.cross(east,pole)
    az=(np.arctan2(rays@east,rays@north)*N/(2*np.pi))%N
    el=np.rad2deg(np.arcsin(np.clip(rays@pole,-1,1)))
    bins=np.rint(az).astype(int)%N
    def avg(weight):
        a=np.bincount(bins,weight,minlength=N)
        return np.bincount(bins,weight*el,minlength=N)/np.maximum(a,1e-8),a
    y,a=avg(w)
    y,a=avg(w/(1+((el-y[bins])/1.5)**2))
    good=a>.15
    if good.sum()<10:return None
    # Repair narrow spikes. Preserve the support mask separately from gap fills.
    x=np.arange(N)
    z=np.interp(x,x[good],y[good],period=N)
    med=np.median([np.roll(z,j) for j in range(-3,4)],axis=0)
    z=med+np.clip(z-med,-.6,.6)
    return z,good

def reconstruct(ids,links,edge,f):
    parts=[]
    for R in components(ids,links):
        p=profile(R,edge,f)
        if p is not None:parts.append((len(R),*p))
    return sorted(parts,key=lambda t:-t[0])
