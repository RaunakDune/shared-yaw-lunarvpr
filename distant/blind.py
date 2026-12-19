"""Match signed summit and notch prominence without terrain-conditioned poses."""
import numpy as np
from numpy.fft import rfft,irfft

def corr(x,y):
    return irfft(rfft(x).conj()*rfft(y),n=720)

def prominence(h,k):
    a=h-np.roll(h,k,axis=-1)
    b=h-np.roll(h,-k,axis=-1)
    t=np.minimum(abs(a),abs(b))*(a*b>0)
    return np.sign(a)*t/(.35+t)

def blind(H,V,parts):
    A=V[:2]
    total=np.zeros(A.shape[:2])
    weight=0.
    for Y,W in parts:
        # One free heading per connected camera component, shared across scales.
        dot=xx=yy=0.
        for k in (4,10,20):
            w=(W&np.roll(W,k)&np.roll(W,-k)).astype(float)
            x=prominence(Y,k)
            h=prominence(H,k)
            dot=dot+corr(w*x,A*h)
            xx=xx+corr(w*x*x,A)
            yy=yy+corr(w,A*h*h)
        score=dot/np.sqrt((2+xx)*(2+yy))
        total+=W.sum()*score.max(-1)
        weight+=W.sum()
    return total/max(1,weight)
