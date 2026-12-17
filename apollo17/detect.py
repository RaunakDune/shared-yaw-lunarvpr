import numpy as np,cv2
def locate_reseau_grid(im):
    h,w=im.shape
    # Thin dark line response, requiring support in both axes
    s=w/3587
    a=cv2.resize(im,(3587,round(h/s)),interpolation=cv2.INTER_AREA).astype('f')
    a=cv2.GaussianBlur(a,(3,3),.65)
    resp=[]
    for axis in (0,1):
        z=np.minimum(np.roll(a,-4,axis),np.roll(a,4,axis))-a
        v=cv2.blur(z,(55,1) if axis==0 else (1,55))
        resp.append(v)
    score=np.minimum(*resp)
    score[:,:530]=score[:,-530:]=0
    score[:100]=score[-100:]=0
    mx=cv2.dilate(score,np.ones((41,41),np.uint8))
    y,x=np.where((score==mx)&(score>1.2))
    order=score[y,x].argsort()[::-1][:220]
    x=x[order];y=y[order];v=score[y,x]
    if len(x)<7:return None
    # Find the dominant period and phase near 500 px per 10 mm.
    p=np.arange(470,536,1)[:,None]
    weight=np.minimum(v,40)**1.5
    zx=np.exp(2j*np.pi*x/p)@weight
    zy=np.exp(2j*np.pi*y/p)@weight
    k=np.argmax(abs(zx*zy))
    pitch=float(p[k,0])
    return dict(x=x*s,y=y*s,p=pitch*s,w=v)

