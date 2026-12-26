"""Known answers for the offset model, and a check that the closing link is independent of the fit. python checks.py"""
from offset import *
import rings
rng=np.random.default_rng(0)
def ring(kappa,alpha,wob=0,noise=.0008,rough=.08,out=.1,n=24):
    R=np.stack([rotation([15*i+rng.normal(0,.5),-9+4*np.sin(i*.42),5*np.sin(i*.67)]) for i in range(n)]);c=center(R,rng.normal(0,wob,(n,3)),np.array([kappa,alpha,0,0]))
    r=np.exp(rng.uniform(np.log(1.2),np.log(600),40000));az=rng.uniform(0,2*np.pi,len(r));P=np.stack([r*np.sin(az),-1+rng.normal(0,rough/1.5,len(r))+.03*np.maximum(r-40,0)*(1+np.cos(3*az)),r*np.cos(az)],1);M=[];L=[]
    vis=[]
    for k in range(n):
        q=(P-c[k])@R[k];ok=(q[:,2]>0)&(abs(q[:,0]/q[:,2])<.45)&(abs(q[:,1]/q[:,2])<.45);vis.append((ok,q))
    for st in (1,2):
        for i in range(n):
            j=(i+st)%n;i_,j_=min(i,j),max(i,j);z=np.flatnonzero(vis[i_][0]&vis[j_][0]);z=rng.permutation(z)[:150]
            x,y=[vis[k][1][z]/np.linalg.norm(vis[k][1][z],axis=1)[:,None]+rng.normal(0,noise,(len(z),3)) for k in (i_,j_)];b=rng.random(len(z))<out;y[b]+=rng.normal(0,.1,(b.sum(),3));y/=np.linalg.norm(y,axis=1)[:,None];x/=np.linalg.norm(x,axis=1)[:,None]
            M.append(np.c_[np.full(len(z),i_),np.full(len(z),j_),x,y])
            w=np.ones(len(z))
            for s in (.05,.02,.008,.004):
                U,_,V=np.linalg.svd((x*w[:,None]).T@y);D=np.diag([1,1,np.linalg.det(U@V)]);Rij=U@D@V;w=1/(1+(np.linalg.norm(x@Rij-y,axis=1)/s)**2)**2
            L.append(np.r_[i_,j_,(w>.3).sum(),.002,Rij.ravel()])
    return R,np.array(L),np.concatenate(M)
ang=lambda A:np.rad2deg(np.linalg.norm(log(A)))
if __name__=='__main__':
    for kappa,alpha,wob in [(0,0,0),(.4,.2,0),(.4,.2,.03),(.6,-.2,.03)]:
        R,L,M=ring(kappa,alpha,wob);N,s=links(24,L,M);A,B=rings.steps(L,24),rings.steps(N,24);w=rings.path(A,B,24);err=lambda Q:np.median([ang((R[int(q[0])].T@R[int(q[1])]).T@q[4:13].reshape(3,3)) for q in Q])
        print('offset %.2f side %.2f unsteadiness %.2f | fitted %.3f (sd %.3f) %.3f | link error rotation %.2f offset %.2f deg | excess turn %.1f to %.1f'%(kappa,alpha,wob,s['g'][0],s['sd'][0],s['g'][1],err(L),err(N),rings.close(A,w)[0],rings.close(B,w)[0]))
        assert abs(s['g'][0]-kappa)<.03 and err(N)<.15 and abs(rings.close(B,w)[0])<2
    # inflate every image bearing's tangent by 4 percent: a wrong focal length must reopen the turn, so closure tests it
    R,L,M=ring(.4,.2,.03)
    for k in (1.,1.04):
        Q=M.copy()
        for c in (2,5):Q[:,c:c+2]*=k;Q[:,c:c+3]/=np.linalg.norm(Q[:,c:c+3],axis=1)[:,None]
        N,s=links(24,L,Q);B=rings.steps(N,24);w=rings.path(B,B,24);print('bearings scaled by %.2f: excess turn %.1f'%(k,rings.close(B,w)[0]))
    # the pairs that cross the seam must not touch the joint fit
    a=solve(24,L[L[:,1]-L[:,0]<=2],M[M[:,1]-M[:,0]<=2]);b=links(24,L,M)[1];assert np.allclose(a['R'],b['R']);print('seam pairs leave the joint fit unchanged')
