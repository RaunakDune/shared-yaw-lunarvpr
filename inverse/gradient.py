"""Local derivative check on a smooth synthetic surface away from visibility events."""
from render import T,t,Terrain,np,rad
v,u=np.mgrid[-100:101,-100:101]
z=(4*np.sin(u/4)+2*np.cos(v/6)).astype('f')
terrain=Terrain(z,50,np.zeros((1,2)))
def fun(a):
    yaw,az,el=a
    pitch=T(-.069+np.arange(11)*.002)
    rays=t.stack([yaw.sin()*pitch.cos(),pitch.sin(),yaw.cos()*pitch.cos()],-1)
    hit=terrain.hit(rays[None,None,None])
    return terrain.light(hit,t.stack([az,el])[None],True).mean()
a=T([.350123,65.,11.]).requires_grad_()
fun(a).backward()
diff=[]
for i,h in enumerate([.001,.02,.01]):
    b=t.zeros_like(a);b[i]=h
    diff.append(float((fun(a+b)-fun(a-b))/(2*h)))
print('autograd',a.grad,'central differences',diff)
np.testing.assert_allclose(a.grad.cpu().numpy(),diff,atol=5e-4,rtol=.03)
