from measure import N,blur,lights,cv2,np

def ground(surf,pose,f,feat):
    d,rim,norm=surf.view(pose,f,N)
    M,G,I=feat
    mask=M*cv2.erode((d>0).astype('f'),np.ones((9,9),'f'))
    # A ridge is a jump in depth inside the terrain mask.
    jumps=np.abs(np.diff(np.log(np.maximum(d,1)),axis=0,prepend=np.log(np.maximum(d[:1],1))))
    ridge=np.clip((jumps-.22)/.8,0,1)*mask
    edge=blur(ridge,.95)*mask
    cr=blur(rim,.9)*mask
    nr=int((ridge>.25).sum())
    nc=int(((rim>.20)&(mask>0)).sum())
    def alignment(template):
        return (template*G).sum()/(template.sum()+15)
    # Bandpass comparisons against rendered low-Sun images under sixteen lights.
    # Masked normalized smoothing prevents the sky from leaking into these images.
    normal=norm.reshape(-1,3)@lights
    shade=np.sqrt(np.maximum(normal,0)).reshape(N,N,16)
    sh=shade*mask[...,None]
    def normblur(s):
        return blur(sh,s)/np.maximum(blur(mask,s)[...,None],.01)
    pred=(normblur(.8)-normblur(3))*mask[...,None]
    # Compare locally varying image intensity with the illuminated terrain.
    q=I*mask
    def ncc(p,q):
        p=p.reshape(-1,p.shape[-1])
        q=q.ravel()
        return (q@p)/np.sqrt((q@q+1000)*((p*p).sum(0)+.1))
    scores=ncc(pred,q)
    return [alignment(edge),alignment(cr),*scores]
