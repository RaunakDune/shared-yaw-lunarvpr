"""Diagnosis 3: the laboratory test on simulated sandboxes that differ only in their rocks.   python simlab.py OUT STYLE...
Groups of twelve places with the camera positions, lamp directions, field of view and six pictures of the laboratory test (lab.py). Every style uses the same places, rock positions and sizes. Styles: facets, same (facets as bright as the soil), mounds (rocks of the earlier training ground), brightmounds, none."""
import sys;OUT=sys.argv[1];STY=sys.argv[2:];sys.argv=sys.argv[:1]
from nets_pl import *
from box import *
import json,time,os
NG=int(os.environ.get('NG','4'));FOV=float(os.environ.get('FOV','14.5'));SAME=os.environ.get('SAME','0')!='0';UP=float(os.environ.get('UP','0'));NETS=[x.split(':') for x in os.environ.get('NETS','pub:322 ft2:322 A:224 C:322').split()];nets=[]
for n,s in NETS:nets.append((n,Bank().mix(n,1),int(s)))
def visits(P,lk,rng):          # FOV: field of view. UP: raises the target by so many meters. SAME: the lamp stays, the camera moves up to 0.3 m
    out={}
    for s in SUN:
        li=P.light(30.+rng.uniform(-2,2) if SAME else float(s),8.)
        for p,view in (('A',180.),('C',100.)):
            a=np.deg2rad(view);d=np.array([np.sin(a),np.cos(a)]);r=np.array([-d[1],d[0]]);V=[]
            for b in (-.15,.15):
                e=d*3.2+r*b;e=e+(rng.uniform(-.3,.3,2) if SAME else 0);eye=(e[0],e[1],P.base+1.85)
                for o in ((-.75,.1),(0.,.1),(.75,.1)) if p=='A' else ((-.6,.1),(0.,-.1),(.5,.4)):t=r*o[0]+d*o[1];V.append(P.shoot(eye,(t[0],t[1],P.base+UP),FOV,li,lk)[0])
            out[p,s]=np.stack(develop(rng,V,lk))
    return out
res={};t0=time.time();show=[]
for sty in STY:
    H_={n:[] for n,_,_ in nets}
    for g in range(NG):
        q=np.random.default_rng([5,g]);k=dict(density=q.uniform(1.,2.2));kind={'facets':'facets','same':'facets','mounds':'mounds','brightmounds':'mounds','none':'none'}[sty]
        st=Style(np.random.default_rng([6,g]),kind,**k)
        if sty=='same':st.bright,st.spread,st.dust=1.,0.,0.
        L={}
        for j in range(12):
            lk=look(np.random.default_rng([7,g,j]));lk.update(level=.7,gamma=1/2.2,each=1.);P=Place(1000*g+j,st)
            for (p,s),v in visits(P,lk,np.random.default_rng([8,g,j])).items():L[T[j],p,s]=v
            if g<2 and j<2:show.append(np.hstack([cv2.resize(L[T[j],p,s][1],(220,220),interpolation=cv2.INTER_AREA) for p in 'AC' for s in SUN]))
        for n,net,side in nets:r=lab_score([lab_describe(net,L,side)]);H_[n].append((r['light'].mean(1).tolist(),r['side'].mean(1).tolist()))
        print(sty,g,{n:'%.0f/%.0f'%(100*np.mean([x[0] for x in v]),100*np.mean([x[1] for x in v])) for n,v in H_.items()},round(time.time()-t0),flush=True)
    res[sty]=H_;json.dump(res,open(f'data/simlab_{OUT}.json','w'));cv2.imwrite(f'simlab_{OUT}.jpg',np.vstack(show),[1,85])
