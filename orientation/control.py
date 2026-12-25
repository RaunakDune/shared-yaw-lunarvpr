"""Compare aligned and displaced templates on common support at fixed gains."""
from study import *
def check():
    cfg=json.load(open('config.json'))
    results=[]
    for name,ms in [('ordinary',ordinary),('north',polar[:2]),('south',polar[2:]),('polar',polar),('Apollo',apollo)]:
        losses=[];hits=[]
        for m in ms:
            d=np.load(f'common{m}.npz')
            orig=np.load(f'feature{m}.npz')
            for k in ['P','valid','sun','pixels']:np.testing.assert_array_equal(d[k],orig[k])
            s,x,y,n=load(m)
            if m in apollo:
                lab=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
                groups=[np.flatnonzero(lab['pan']==p) for p in np.unique(lab['pan'])]
            else:groups=np.arange(len(d['X'])).reshape(-1,12)
            X=pool(d['X'].astype(float),groups)
            a=cfg['joint']
            z=[cfg['sky']*s+a['gain']*project(X,ids,a['weights']) for ids in [[0,1],[7,6]]]
            hits.append(np.stack([(q>=q[np.arange(len(y)),y,None]).sum(1)==1 for q in z],1))
            losses.append(np.stack([bits(q,y) for q in z],1))
        h=np.concatenate(hits)
        b=np.concatenate(losses)
        results.append(dict(sample=name,n=len(h),aligned=h[:,0].sum(),shifted=h[:,1].sum(),
           wins=(h[:,0]&~h[:,1]).sum(),losses=(h[:,1]&~h[:,0]).sum(),aligned_bits=b[:,0].mean(),shifted_bits=b[:,1].mean()))
    save('common_support',results)
if __name__=='__main__':check()
