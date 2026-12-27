"""After the test: is the result on the Artemis regions sound? Nothing is tuned here.  python robust.py swap|clock|map OUT BLOCK...
swap    photographs of one block on the map of the other block of the same region, where the true place is absent. The station with the same number should win one time in eleven
flip    candidates in reverse order. Every decision must stay
clock   the time is wrong by 12 hours, so the Sun of the map is off by 6 degrees
map     another 1 m (standard deviation) of error at 15 m and at 300 m on the 5 m map, which the matcher does not know about"""
import sys,os
from pathlib import Path
HERE=Path(__file__).resolve().parent;MODE=sys.argv[1];sys.argv=['run.py',*sys.argv[2:]];src=(HERE/'run.py').read_text()
def rep(a,b):
    global src
    assert src.count(a)==1,a;src=src.replace(a,b)
if MODE in ('swap','flip'):
    rep("K=torch.as_tensor(np.load(bk),device=dev).float()","K=torch.as_tensor(np.load(bk),device=dev).float();K=K if MODE=='swap' else K.reshape(5,n,-1,720).flip(1).reshape(K.shape)")
    rep("bk=DATA/f'bank/{b}_{j}_{key}.npy'","bk=DATA/f'bank/{int(b)+(10 if int(b)<611 else -10) if MODE==\"swap\" else b}_{j}_{key}.npy';assert bk.exists()")
    if MODE=='flip':rep("L=L.cpu().numpy().astype(float);lp=","L=L.cpu().numpy().astype(float)[::-1];lp=")
if MODE=='clock':
    rep("bk=DATA/f'bank/{b}_{j}_{key}.npy'","az,el=later(D[j]+np.load(TERR/f\"polar{BLOCKS[str(b)]['region']}.npz\")['center'],az,el,12*.50816);bk=DATA/f'bank/clock{b}_{j}_{key}.npy'")
if MODE=='map':
    rep("w=np.random.default_rng(590000+int(block))","w=np.random.default_rng(590000+int(block))")
    rep("z=z+relief(rng,3200,5.,15.,.3)","r2=np.random.default_rng(991000+int(block));z=z+relief(r2,3200,5.,15.,1.)+relief(r2,3200,5.,300.,1.);z=z+relief(rng,3200,5.,15.,.3)")
    rep("bk=DATA/f'bank/{b}_{j}_{key}.npy'","bk=DATA/f'bank/map{b}_{j}_{key}.npy'")
def later(p,az,el,turn):
    """Azimuth on the polar grid and elevation of the Sun after the Moon has turned by some degrees."""
    import numpy as np
    r=np.hypot(*p);lat=-(np.pi/2-2*np.arctan(r/2/1737400.));lon=np.arctan2(*p);A=np.deg2rad(az)-lon;e=np.deg2rad(el);dec=np.arcsin(np.sin(lat)*np.sin(e)+np.cos(lat)*np.cos(e)*np.cos(A));H=np.arctan2(-np.sin(A)*np.cos(e),np.cos(lat)*np.sin(e)-np.sin(lat)*np.cos(e)*np.cos(A))
    back=np.arctan2(-np.sin(H)*np.cos(dec),np.cos(lat)*np.sin(dec)-np.sin(lat)*np.cos(dec)*np.cos(H));assert abs(np.angle(np.exp(1j*(back-A))))<1e-6;H+=np.deg2rad(turn);s=np.sin(lat)*np.sin(dec)+np.cos(lat)*np.cos(dec)*np.cos(H);A=np.arctan2(-np.sin(H)*np.cos(dec),np.cos(lat)*np.sin(dec)-np.sin(lat)*np.cos(dec)*np.cos(H));return float(np.rad2deg(A+lon)%360),max(.05,float(np.rad2deg(np.arcsin(s))))
exec(compile(src,'run','exec'))
