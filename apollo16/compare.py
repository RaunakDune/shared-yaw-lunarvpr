"""Single-frame profile controls for the Apollo 16 and 17 archives."""
import subprocess,sys,ctypes as ct
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial import cKDTree

def compile_metrics():
    # Instrument the frozen solver without changing its pose updates.
    src=Path('solver.cpp').read_text(encoding='utf-8-sig')
    assert src.count('double res[N];')==1
    src=src.replace('double res[N];','double res[N],sx=0,sy=0,sxx=0,syy=0,sxy=0,sse=0;')
    src=src.replace('sim+=w[j]', '''double obs=pred-e;
                    sx+=w[j]*obs; sy+=w[j]*pred;
                    sxx+=w[j]*obs*obs; syy+=w[j]*pred*pred;
                    sxy+=w[j]*obs*pred; sse+=w[j]*e*e;
                    sim+=w[j]''')
    src=src.replace('if(pass==0)coarse=score;', '''if(pass==0)coarse=score;
                float *dest=out+5*(iq*720+k)+(pass==0?0:2);
                dest[0]=-sse/(sw+1e-9);
                dest[1]=(sw*sxy-sx*sy)/sqrt(std::max(1e-14,(sw*sxx-sx*sx)*(sw*syy-sy*sy)));''')
    src=src[:src.index('        o[0]=score')]+'''        o[4]=score-.5*pow((pitch+12)/9,2)-.5*pow(roll/6,2);
    }
 }
}
'''
    subprocess.run(['g++','-x','c++','-O3','-ffast-math','-march=native','-fopenmp','-shared','-fPIC','-','-o','metrics.so'],input=src.encode(),check=True)

def descriptors(h,valid,wrap):
    # Land et al. signal features. Use a half-degree sampling grid.
    if wrap:
        h=np.tile(h,3); valid=np.tile(valid,3)
    for sigma in (1.5,3.,6.):
        response=h-gaussian_filter1d(h,sigma)
        peaks=np.r_[find_peaks(response,prominence=.025)[0],find_peaks(-response,prominence=.025)[0]]
        width=int(3*sigma)
        feats=[]; offsets=[]
        for j in peaks:
            if wrap and not (720<=j<1440):continue
            if j<width or j+width>=len(h) or not valid[j]:continue
            sl=slice(j-width,j+width+1)
            if valid[sl].mean()<.8:continue
            y=h[sl].copy(); y-=y[0]
            x=np.arange(len(y))*.5
            ang=np.arctan2(y[-1],x[-1])
            u=x*np.cos(ang)+y*np.sin(ang)
            v=y*np.cos(ang)-x*np.sin(ang)
            u=2*u/u[-1]-1
            feats.append(np.polynomial.polynomial.polyfit(u,v,4))
            offsets.append(j%720 if wrap else j)
        yield np.asarray(offsets),np.array(feats)

def features(h,edges,f):
    # Each match casts a soft vote for its implied relative rotation.
    refs=[]
    for z in h:
        refs.append([(idx,cKDTree(vec) if len(idx) else None) for idx,vec in descriptors(z[::5],np.ones(720,bool),True)])
    out=np.zeros((len(edges),len(h)))
    x=(18+5*np.arange(96)-255.5)/f
    pitch=np.deg2rad(-12)
    for i,edge in enumerate(edges):
        y=(255.5-edge[:,0])/f
        az=np.rad2deg(np.arctan2(x,np.cos(pitch)-np.sin(pitch)*y))
        el=np.rad2deg(np.arcsin((np.cos(pitch)*y+np.sin(pitch))/np.sqrt(1+x*x+y*y)))
        good=edge[:,1]>.2
        if good.sum()<6:continue
        order=np.argsort(az[good])
        grid=np.arange(-22,22.01,.5)
        z=np.interp(grid,az[good][order],el[good][order])
        mask=(abs(grid[:,None]-az[good]).min(1)<.8)
        query=list(descriptors(z,mask,False))
        for j,ref in enumerate(refs):
            votes=np.zeros(720)
            for (idx,tree),(q,v) in zip(ref,query):
                if tree is None or not len(q):continue
                dist,ix=tree.query(v,k=list(range(1,min(5,len(idx))+1)))
                offset=(idx[ix]-q[:,None]+44)%720
                np.add.at(votes,offset,1/(1+(dist/.25)**2))
            out[i,j]=gaussian_filter1d(votes,2.,mode='wrap').max()
    return out

if __name__=='__main__':
    compile_metrics()
    op=ct.CDLL('./metrics.so').solve
    op.restype=None
    for mission in (16,17):
        base=Path('.') if mission==16 else Path('../apollo17')
        D=np.load(base/'validation.npz')
        h=np.ascontiguousarray(gaussian_filter1d(np.load(base/'maps.npz')['regional'][:,:,0],1,axis=1,mode='wrap'),dtype='f')
        result={}
        for k,f in [('film',512*60/54),('nominal',256/np.tan(np.deg2rad(24.5)))]:
            edges=np.ascontiguousarray(D[k+'_edge'],dtype='f')
            a=np.empty((len(edges),len(h),720,5),dtype='f')
            op(ct.c_void_p(h.ctypes.data),ct.c_void_p(edges.ctypes.data),len(edges),len(h),ct.c_double(f),ct.c_void_p(a.ctypes.data))
            print(mission,k,'solver agreement',np.mean(a[:,:,:,4].max(2).argmax(1)==D[k].argmax(1)),flush=True)
            for j,name in enumerate(['l2','ncc','fit_l2','fit_ncc']):
                result[k+'_'+name]=a[:,:,:,j].max(2)
            result[k+'_dog']=features(h,edges,f)
        np.savez_compressed('metrics%d.npz'%mission,**result)

