"""Sanity checks for solar axes, visibility, shadow polarity and invalid rays."""
from shadow import *
z=np.zeros((101,101),'f')
xy=gpu([[[[1,0],[0,0]]]])
def render():
    return rays(xy,field(z,10),10,None,1737400)
L,V,G=render()
assert G.flatten().tolist()==[1.,0.]
assert (V==1).all()
assert torch.allclose(L[0,[0,12],0,0],gpu(np.sin(np.deg2rad([8,28]))**.61),atol=1e-5)
z[38:43,:]=30
L,V,G=render()
# North ridge about 100 m away blocks low northern light only.
assert V[0,[0,3,6,9,12],0,0].tolist()==[0.,1.,1.,1.,1.]
edge=torch.zeros((1,1,80,80),device='cuda')
edge[:,:,:,40:]=1
one=torch.ones_like(edge)
ok=one.clone()
ok[:,:,:4]=ok[:,:,-4:]=ok[:,:,:,:4]=ok[:,:,:,-4:]=0
dx,dy=grad(edge)
a,n=compare([(dx,dy,ok),(-dx,-dy,ok)],one,edge,one)
v=a[0,0]
assert v[0,2]>0 and v[0,2]==-v[1,2] and v[0,3]==v[1,3] and v[0,6]==0
print('Flat ground, invalid ray, north ridge, polarity and shift passed')
