"""Simulated places for choosing and testing.   python ground_pl.py OUT SEED FIRST LAST
Every group is twelve places, seen from two camera places 80 degrees apart (A, C) under four Suns at 30, 180, 270 and 350 degrees, as in the laboratory test. Field of view, distance, camera height, height of the Sun, soil and rocks are drawn for every group. Six pictures for every visit.
OUT/{group}.npz: pictures (12, 2, 4, 6, 336, 336)"""
import os,sys,time
from pathlib import Path
from box import *
torch.set_grad_enabled(False);SUN=(30.,180.,270.,350.)
def group(a):
    seed,g,out=a;torch.set_num_threads(1);torch.set_grad_enabled(False)
    if (out/f'{g}.npz').exists():return g,0
    t0=time.time();q=np.random.default_rng([seed,g]);kind=('facets','facets','facets','none')[g%4];st=Style(np.random.default_rng([seed+1,g]),kind,**({'density':q.uniform(.5,2.2)} if kind!='none' else {}));fov=float(np.exp(q.uniform(np.log(14),np.log(50))));d=float(q.uniform(1.6,3.6));h=float(q.uniform(.7,1.9));el=float(q.uniform(3.,12.));I=np.zeros((12,2,4,6,336,336),'uint8')
    for j in range(12):
        P=Place(seed*100000+1000*g+j,st);rng=np.random.default_rng([seed+2,g,j]);lk=look(rng);lk.update(each=1.)
        for s,az in enumerate(SUN):
            li=P.light(az,el)
            for p,view in enumerate((180.,100.)):
                a=np.deg2rad(view);u=np.array([np.sin(a),np.cos(a)]);r=np.array([-u[1],u[0]]);V=[];w=min(.75,.5*d*np.tan(np.deg2rad(fov/2))*2)
                for b in (-.15,.15):
                    e=u*d+r*b
                    for o in ((-w,.1),(0.,.1 if p==0 else -.1),(w,.1 if p==0 else .4)):t=r*o[0]+u*o[1];V.append(P.shoot((e[0],e[1],P.base+h),(t[0],t[1],P.base),fov,li,lk,0.,336,1.5)[0])
                I[j,p,s]=np.stack(develop(rng,V,lk))
    np.savez_compressed(out/f'{g}.npz',I=I,kind=kind,fov=fov,d=d,h=h,el=el,density=st.density if kind!='none' else 0.,slope=st.slope);return g,time.time()-t0
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(parents=True,exist_ok=True);import torch.multiprocessing as mp
    with mp.get_context('spawn').Pool(int(os.environ.get('P','12'))) as pool:
        for g,t in pool.imap_unordered(group,[(int(sys.argv[2]),g,out) for g in range(int(sys.argv[3]),int(sys.argv[4])+1)]):print(g,round(t),'s',flush=True)
    print('done')
