"""Circular descriptors and masked, common-yaw correlation."""
import numpy as np
from reconstruct import N
from numpy.fft import rfft,irfft

freq=np.arange(N//2+1)
def blur(x,sigma):
    return irfft(rfft(x)*np.exp(-.5*(freq*np.deg2rad(sigma))**2),n=N)
def norm(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-10)
def corr(x,t):
    return irfft(np.conj(rfft(x))*rfft(t),n=N)

def bands(x,mask):
    smooth=[blur(x*mask,s)/np.maximum(blur(mask,s),.02) for s in (.65,2.5,9.,30.)]
    # Compress large responses so an isolated foreground object cannot dominate the spectrum.
    return np.stack([np.tanh((a-b)/c) for a,b,c in zip(smooth,smooth[1:],(.18,.42,1.0))],axis=-2)

def signature(x):
    F=rfft(x)
    F[...,0:2]=0
    F[...,100:]=0
    mag=norm(np.sqrt(abs(F)))
    # Translation-invariant third-order products retain relative phase.
    i,j=np.triu_indices(24)
    i+=2
    j+=2
    b=F[...,i]*F[...,j]*np.conj(F[...,i+j])
    return F,mag,norm(b/(abs(b)+1e-10)**.8)

class Bank:
    def __init__(self,T):
        self.z=blur(T[:,::5],.65)
        self.F,self.mag,self.b=signature(self.z)
        self.t=bands(self.z,np.ones(N))
    def score(self,z,valid):
        F,mag,b=signature(blur(z,.65))
        m=self.mag@mag
        bis=(self.b@np.conj(b)).real
        cross=self.F*np.conj(F)
        phase=irfft(cross/(abs(cross)+1e-8),n=N).max(1)*N/196
        mask=valid.astype(float)
        v=bands(z,mask)
        # Suppress unreliable responses where only a small arc is visible.
        weight=mask*np.minimum(1,np.stack([blur(mask,s) for s in (2.5,9.,30.)])*2).clip(0,1)
        def align(u,w):
            q=corr(w*u,self.t)
            energy=corr(w,self.t**2)
            den=np.sqrt(((u*u*w).sum(1)[:,None]+.2)*(np.maximum(energy,0)+.2))
            return (q/den).mean(1)
        a=align(v,weight)
        mirror=align(v[:,::-1],weight[:,::-1])
        return np.stack([m,bis,phase,a.max(1),mirror.max(1)]),a.argmax(1)
    def predict(self,parts):
        if not parts:return np.zeros((6,len(self.z)))
        values=np.stack([self.score(z,w)[0] for n,z,w in parts])
        avg=np.average(values,axis=0,weights=[w.sum() for n,z,w in parts])
        return np.vstack([avg,values[0,3]])
