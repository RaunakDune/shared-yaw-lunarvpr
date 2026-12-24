"""Matched synthetic targets with forward-facing parallel stereo cameras."""
from information import *
def requirement(R,cell,cfg,known=False):
    rot,move,_=cfg['motion']
    a=cfg['sigma']**2+(0 if known else rot**2)
    c=0 if known else move
    # First-order range SD from central disparity and baseline length uncertainty.
    return R*np.sqrt(2*(R*R*a+c*c))/cell

def sweep(cfg):
    rng=np.random.default_rng(133094)
    rows=[];calc=[]
    for R in [5,10,20,40,80]:
        for cell in [2,5]:
            calc.append(dict(range_m=R,cell_m=cell,exact=requirement(R,cell,cfg,True),
                             uncertain=requirement(R,cell,cfg),max_centered=2*R*np.tan(np.deg2rad(24.5))))
    save('requirements',calc)
    for m in test:
        cloud=np.load(f'../structure/cloud{m}.npz')
        step=int(cloud['step'])
        _,query=synthetic(m,step)
        for j in range(12):
            obs,pts,_,_=simulate(m,j,query[j:j+1],step)
            # One ideal rectified rig per look direction. Midpoint at the station.
            # Retain projected points exactly, with synthetic surface elevations.
            R=np.linalg.norm(pts[:,[0,2]],axis=1)
            N=len(R)
            for control in ['exact','uncertain']:
                angle,center,_=cfg['motion']
                if control=='exact':angle=center=0.
                # Common random numbers across baselines within this condition.
                tilt=rng.normal(size=(N,2,3))*angle
                jitter=rng.normal(size=(N,2,3))*center
                delta=rng.normal(size=(N,2,2))*cfg['sigma']
                for B in [0.,.05,.1,.25,.5,1.,2.,4.,8.,16.]:
                    v=np.zeros((N,2,3))
                    v[:,:,0]=[B/2,-B/2];v[:,:,1]=pts[:,1,None];v[:,:,2]=R[:,None]
                    v=np.einsum('...ij,...j->...i',b.exp(tilt),v-jitter)
                    xy=v[:,:,:2]/v[:,:,2:]
                    inside=(abs(xy)<np.tan(np.deg2rad(24.5))).all((1,2))
                    xy+=delta
                    disparity=xy[:,0,0]-xy[:,1,0]
                    est=B/np.maximum(disparity,1e-12)
                    for lo,hi in [(2,10),(10,20),(20,40),(40,80)]:
                        sel=(R>=lo)&(R<hi)
                        good=sel&inside&(disparity>0)&(B>0)
                        rows.append(dict(region=m,group=j,cameras=control,baseline=B,lo=lo,hi=hi,
                             total=int(sel.sum()),inside=int((inside&sel).sum()),positive=int(good.sum()),
                             two=int((good&(abs(est-R)<=2)).sum()),five=int((good&(abs(est-R)<=5)).sum())))
    save('stereo',rows)
    table=[]
    for control in ['exact','uncertain']:
        for lo in [2,10,20,40]:
            for B in sorted(set(r['baseline'] for r in rows)):
                block=[r for r in rows if r['cameras']==control and r['lo']==lo and r['baseline']==B]
                counts={k:sum(r[k] for r in block) for k in ['total','inside','positive','two','five']}
                table.append(dict(cameras=control,lo=lo,baseline=B,**counts))
    save('stereo_summary',table)
if __name__=='__main__':sweep(json.load(open('config.json')))
