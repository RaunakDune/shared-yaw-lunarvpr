"""Independent small problems for frame geometry, edge symmetry, and graph sums."""
from graph import *
from itertools import product
rng=np.random.default_rng(725)
U=rng.normal(size=(5,5))
E={pair:rng.normal(size=(3,5,5)) for pair in [(0,2),(2,1),(2,3)]}
post,_,err=beliefs(U,E,1.3)
state=np.array(list(product(range(5),repeat=5)))
logit=U[np.arange(5),state].sum(1)
for (i,j),pot in E.items():logit+=1.3*pot[0,state[:,i],state[:,j]]
exact=np.stack([np.bincount(col,weights=normalize(logit)) for col in state.T])
assert err<1e-9 and np.allclose(exact,normalize(post),atol=1e-7)
assert np.allclose(post[4],U[4])
assert np.allclose(beliefs(U,E,0)[0],U)
rev={(j,i):v.transpose(0,2,1) for (i,j),v in E.items()}
assert np.allclose(normalize(beliefs(U,rev,1.3)[0]),normalize(post))
v=rng.normal(size=30)
assert np.allclose(marginal(unary(v,14,1.5)[None])[0],opt.logits(v.reshape(-1,5))*1.5/np.sqrt(14))
for m in [*range(8),15,16,17]:
    A,X=poses(m)
    assert np.allclose(A@A.transpose(0,2,1),np.eye(3))
    assert np.allclose(np.einsum('nij,nj->ni',A,X)[:,[0,2]],np.tile(M.offset,(len(X)//5,1)),atol=1e-6)
P=np.array([2500.,150.,12.])
def view(C):
    C=C[:,None,:]
    return C,b.unit(P-C),np.repeat(b.norm(P-C),5,axis=2),np.ones(C.shape[:2])
A=view(np.array([[0.,0,0],[0.,220.,0]]))
B=view(np.array([[10.,200.,0],[0.,400.,0]]))
potential=factors(A,B)
assert np.allclose(potential,factors(B,A).transpose(0,2,1))
assert np.allclose(potential[0],np.log1p(1/.04))
opposite=factors(A,(B[0],-B[1],B[2],B[3]))[0]
tail=np.log1p((.7/(1+4/.018**2)+.3/(1+4/.07**2))/.04)
assert np.allclose(opposite,tail,rtol=.02) and opposite.max()<potential[0].min()/100
print('Exact tree, edge reversal, isolation, offsets, common landmark and cheirality passed.')
