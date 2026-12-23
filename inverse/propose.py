"""Run locally. Export pose hypotheses without labels for the rendering job."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path('../distant').resolve()))
from far import np,inputs,M,initial,opt,base,beta,p

def prepare(m):
    data,archive=inputs(m)
    groups,E,f=data[:3]
    if m<8:_,q,step=M.maps(m)
    poses=[];frames=[];scores=[];offsets=[]
    for j,ids in enumerate(groups):
        obs=M.synth(m,j,q[j:j+1],step)[0] if m<8 else archive[f'arr_{j}']
        tr=base.split(obs,j)[0] if len(obs) else obs
        if len(tr):_,_,v,Q,_=initial(data,ids,tr)
        else:
            raw,pose,_=opt.solve_group(data,ids,{'zero':[(0,1)]})
            v=raw['zero_0_1'].ravel()
            Q=opt.rotations(pose['zero_0_1'].reshape(len(ids),-1,3))
        z=beta*(v.reshape(-1,5)+opt.prior)/np.sqrt(len(ids))
        k=z.argmax(1)
        valid=np.flatnonzero(E[ids,:,1].mean(1)>=.1)
        if not len(valid):valid=np.arange(len(ids))
        t=valid[np.linspace(0,len(valid)-1,8).round().astype(int)]
        poses.append(Q[t][:,5*np.arange(len(k))+k])
        frames.append(ids[t]);scores.append(z.max(1));offsets.append(M.offset[k])
    Path('work').mkdir(exist_ok=True)
    np.savez(f'work/cam{m}.npz',Q=np.stack(poses),ids=frames,offset=offsets,f=f)
    np.savez(f'prior{m}.npz',U=scores,y=p.labels(m,groups))
    print(m,flush=True)
if __name__=='__main__':
    for m in map(int,sys.argv[1:]):prepare(m)
