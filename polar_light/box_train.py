"""Training places for the image networks: three visits to small pieces of ground under Suns of any direction.   python box_train.py OUT FIRST_RUN LAST_RUN
A run is a group of fourteen places with the same soil, the same kind of rocks and the same number of them. A visit is eight photographs from one camera place, 1.2 to 5 m from the middle and 0.5 to 1.9 m high, with a field of view of 13 to 60 degrees. Half of the later visits look from within 25 degrees of the first, half from anywhere. The Sun stands below 12 degrees in 70% of the visits.
OUT/{run}_{place}_{visit}.jpg: eight pictures of 336 pixels side by side."""
import os,sys,time,cv2
from pathlib import Path
from box import *
torch.set_grad_enabled(False);RES=336
def camera(rng,first,like=None):
    c=dict(d=math.exp(rng.uniform(math.log(1.2),math.log(5.))),h=rng.uniform(.5,1.9),fov=math.exp(rng.uniform(math.log(13),math.log(60))),az=rng.uniform(0,360))
    if like:
        if rng.random()<.5:c['az']=like['az']+rng.uniform(-25,25)
        f=like['d']*rng.uniform(.75,1.35);c['d']=min(max(f,1.),6.);w=like['fov']*rng.uniform(.75,1.35)*like['d']/c['d'];c['fov']=min(max(w,12.),65.)
    return c
def sunlight(rng):return rng.uniform(0,360),(math.exp(rng.uniform(math.log(1.5),math.log(12.))) if rng.random()<.7 else rng.uniform(12,45))
def visit(P,rng,c,sun,lk):
    a=math.radians(c['az']);d=np.array([math.sin(a),math.cos(a)]);r=np.array([-d[1],d[0]]);li=P.light(*sun);V=[];ez=P.height(torch.tensor([[d[0]*c['d']]],device=dev,dtype=torch.float32),torch.tensor([[d[1]*c['d']]],device=dev,dtype=torch.float32)).item();foot=math.hypot(c['d'],c['h'])*math.tan(math.radians(c['fov']/2))
    for i in range(8):
        e=d*c['d']+r*(rng.choice([-1,1])*.15)+rng.normal(0,.03,2);w=max(.25,min(1.2,1.1*foot));t=rng.uniform(-w,w,2)*[1.,.8];q=r*t[0]+d*t[1];V.append(P.shoot((e[0],e[1],ez+c['h']),(q[0],q[1],P.base+.03),c['fov'],li,lk,rng.normal(0,2.5),RES,2.)[0])
    return develop(rng,V,lk)
def group(run,out,n=14,seed=10_000_000):
    g=np.random.default_rng([seed,run]);st=Style(g,('facets','none','mounds')[g.choice(3,p=[.78,.14,.08])]);t0=time.time()
    for j in range(n):
        rng=np.random.default_rng([seed+1,run,j]);P=Place(seed+1000*run+j,st);c0=camera(rng,True);s0=sunlight(rng)
        for v in range(3):
            c=c0 if v==0 else camera(rng,False,c0);s=s0 if v==0 or rng.random()<.2 else sunlight(rng);im=visit(P,rng,c,s,look(rng));cv2.imwrite(str(out/f'{run}_{j}_{v}.jpg'),np.hstack(im),[1,92])
    return st,time.time()-t0
def work(a):
    torch.set_num_threads(1);torch.set_grad_enabled(False);return a[0],*group(*a)
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True);R=[(r,out) for r in range(int(sys.argv[2]),int(sys.argv[3])+1)];p=int(os.environ.get('P','1'))
    if p>1:import torch.multiprocessing as mp;it=mp.get_context('spawn').Pool(p).imap_unordered(work,R)
    else:it=map(work,R)
    for run,st,t in it:print(run,st.rocks,'%.1f rocks per square meter'%st.density,round(t,1),'s',flush=True)
