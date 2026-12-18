from study_sun import *
from film import lattice
if lock.exists():verify()
# Evaluate the calibration objective on training regions only.
cfg=json.load(open('config.json'))
for m in [0,2,4,6]:
    names,x,y=data(m)
    z=predict(x,cfg)
    assert x.shape==(4,12,12,2,5)
    assert np.allclose(x[:,:,:,0,0],x[:,:,:,1,0])
    assert all(v.shape==(4,12,12) and np.isfinite(v).all() for v in z.values())
    assert list(names)==['low','low_reverse','high','high_reverse']
# Axial orientation remains unchanged when contrast reverses.
x,y=np.random.default_rng(8).normal(size=(2,100))
tensor=lambda a,b:np.stack([a*a+b*b,a*a-b*b,2*a*b])
assert np.allclose(tensor(x,y),tensor(-x,-y))
assert np.allclose(tensor(x,y)*np.array([1,1,-1])[:,None],tensor(-x,y))
im=np.full((512,512),140,dtype='f')
for i in range(-2,3):
    for j in range(-2,3):
        x,y=240+98*i,260+98*j
        im[y-8:y+9,x]=20;im[y,x-8:x+9]=20
x,y,pitch,strength=lattice(im)
assert abs(x-240)<=3 and abs(y-260)<=3 and abs(pitch-98)<=1.5 and strength>22
print('Calibration, orientation and grid checks passed')
