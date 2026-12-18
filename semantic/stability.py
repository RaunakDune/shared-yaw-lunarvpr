"""Paired structural-score and pose diagnostics on held-out simulated imagery."""
from study_sun import *
verify()
# Compare candidate patterns independent of softmax temperature.
samples=[];rotations=[]
for m in (1,3,5,7):
    names,x,y=data(m)
    samples.append(x[:,:,:,0,:])
    a=np.load(f'scene{m}.npz')
    pose=a['pose']
    truth=np.load(f'../panorama/pset{m}.npz')['truth'].reshape(144,-1)[:,:3]
    fitted=pose[:,np.arange(144),np.arange(144)//12,1:]
    err=np.abs((fitted-truth+180)%360-180)
    err[a['vis']<.1]=np.nan
    rotations.append(err)
X=np.concatenate(samples,1)
print('Median absolute yaw, pitch, roll error on usable views given the true station')
print(np.round(np.nanmedian(np.concatenate(rotations,1),1),3))
for k,name in enumerate(['sky','boundary','fold','rim','unoriented']):
    a=X[...,k]
    length=np.linalg.norm(a,axis=2)
    valid=length>1e-8
    v=a/np.maximum(length[...,None],1e-8)
    def agreement(i,j):
        c=(v[i]*v[j]).sum(-1)[valid[i]&valid[j]]
        return len(c),round(float(c.mean()),4)
    print(name,'azimuth',agreement([0,2],[1,3]),'elevation',agreement([0,1],[2,3]))


# Post hoc comparison at identical per-frame support. Fix each candidate's
# viewing direction and attitude to that estimated in the third condition.
ref=[];free=[]
for m in (1,3,5,7):
    a=np.load(f'scene{m}.npz')
    keep=(a['vis']>=.1)&(a['vis'][2]>=.1)
    for dest,value in [(ref,np.load(f'scene_fixed{m}.npz')['feature']),(free,a['feature'][:,:,:,0])]:
        v=value.astype(float)
        v-=v.mean(2,keepdims=True)
        v[~keep]=0
        dest.append(v.reshape(4,12,12,12,4).sum(2))
for tag,samples in [('refit',free),('fixed',ref)]:
    x=np.concatenate(samples,1)
    print(tag,'mean cosine, azimuth then elevation, columns boundary fold rim unoriented')
    for left,right in [([0,2],[1,3]),([0,1],[2,3])]:
        a=x[left];c=x[right]
        den=np.linalg.norm(a,axis=2)*np.linalg.norm(c,axis=2)
        v=np.where(den>1e-12,(a*c).sum(2)/np.maximum(1e-12,den),np.nan)
        print(np.round(np.nanmean(v,(0,1)),5),np.isfinite(v).sum((0,1)))
