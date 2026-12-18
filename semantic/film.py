"""Image-only lattice fit for scans without a trusted affine rectification."""
import numpy as np

def lattice(image):
    # Response to a thin dark line with brighter neighbors on both sides.
    a=image.astype('f')
    def bar(axis):
        z=np.minimum(np.roll(a,-2,axis),np.roll(a,2,axis))-a
        return sum(np.roll(z,t,1-axis) for t in range(-7,8))/15
    response=np.minimum(bar(0),bar(1)).clip(0,22)
    # Allow subpixel spacing, small rolls and uncertain mark centers.
    score=np.maximum.reduce([np.roll(response,t,0) for t in range(-2,3)])
    score=np.maximum.reduce([np.roll(score,t,1) for t in range(-2,3)])
    centers=np.arange(224,289)
    k=np.arange(-2,3)
    best=None
    for pitch in np.arange(87,102.1,.5):
        pos=np.rint(centers[:,None]+pitch*k).astype(int)
        temp=score[pos].sum(1)
        sums=temp[:,pos].sum(2)
        a,b=np.unravel_index(sums.argmax(),sums.shape)
        candidate=(float(sums[a,b]),int(centers[b]),int(centers[a]),pitch)
        if best is None or candidate[0]>best[0]:best=candidate
    strength,x,y,pitch=best
    if strength<22:return 255.5,255.5,256/np.tan(np.deg2rad(24.5))/6,strength
    return x,y,pitch,strength
