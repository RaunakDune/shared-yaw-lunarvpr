"""Compile the warp kernel using NVIDIA's runtime compiler, no nvcc required."""
from pathlib import Path
import ctypes as c
import torch
import numpy as np
import sys
sys.path.insert(0,'../perspective')
from attitude import camera,initialize

def checked(rc):
    if rc:raise RuntimeError(rc)

def compile_kernel():
    torch.cuda.init()
    torch.zeros(1,device='cuda')
    root=Path(torch.__file__).resolve().parents[1]
    lib=c.CDLL(str(root/'nvidia/cuda_nvrtc/lib/libnvrtc.so.12'))
    driver=c.CDLL('libcuda.so.1')
    p=c.c_void_p()
    source=Path('pose.cu').read_text(encoding='utf-8-sig').encode()
    checked(lib.nvrtcCreateProgram(c.byref(p),source,b'pose.cu',0,None,None))
    options=(c.c_char_p*2)(b'--gpu-architecture=compute_61',b'--use_fast_math')
    status=lib.nvrtcCompileProgram(p,2,options)
    size=c.c_size_t()
    if status:
        lib.nvrtcGetProgramLogSize(p,c.byref(size))
        log=c.create_string_buffer(size.value)
        lib.nvrtcGetProgramLog(p,log)
        raise ValueError(log.value)
    checked(lib.nvrtcGetPTXSize(p,c.byref(size)))
    code=c.create_string_buffer(size.value)
    checked(lib.nvrtcGetPTX(p,code))
    module,fn=c.c_void_p(),c.c_void_p()
    checked(driver.cuModuleLoadData(c.byref(module),code))
    checked(driver.cuModuleGetFunction(c.byref(fn),module,b'pose'))
    def launch(*args):
        params=[c.c_int(v) if isinstance(v,int) else c.c_void_p(v.data_ptr()) for v in args]
        ptrs=(c.c_void_p*len(params))(*(c.addressof(x) for x in params))
        checked(driver.cuLaunchKernel(fn,(args[-1]+3)//4,1,1,128,1,1,0,c.c_void_p(torch.cuda.current_stream().cuda_stream),ptrs,None))
    return launch

def tensor(a):
    return torch.as_tensor(np.ascontiguousarray(a),dtype=torch.float32,device='cuda')

def prepare(e,f):
    q=camera(e,f)
    w=e[:,1].astype(float)
    level=initialize(q,w) if w.mean()>=.1 else np.eye(3)
    p=np.rad2deg(np.arcsin(level[1,2]))
    r=np.rad2deg(np.arctan2(level[1,0],level[1,1]))
    obs=np.c_[q[:,:2]/q[:,2:],w][1::3].copy()
    obs[obs[:,2]<.05,2]=0
    return obs,[p,r]

def score(kernel,bank,E,F,n=3,K=720):
    ns,P,_=bank.shape
    maps=tensor(bank)
    x,w=np.polynomial.hermite_e.hermegauss(n)
    gh=tensor(np.c_[x,np.log(w/np.sqrt(2*np.pi))+x*x/2])
    obs,init=map(np.stack,zip(*(prepare(e,f) for e,f in zip(E,F))))
    out=[]
    for lo in range(0,len(E),16):
        a=tensor(obs[lo:lo+16])
        b=tensor(init[lo:lo+16])
        z=torch.empty((len(a),3,ns,P,K,4),dtype=torch.float32,device='cuda')
        kernel(maps,a,b,gh,z,int(P*ns),int(K),int(n),int(z.numel()//4))
        # Normalize the yaw prior before mixing noise and position components.
        Z=torch.logsumexp(z[...,:2],dim=-2)-np.log(K)
        peak=z[...,2:].amax(dim=-2)
        out.append(torch.cat([Z,peak],dim=-1).cpu().numpy())
    results=np.concatenate(out)
    results[(E[:,:,1].mean(1)<.1)|((obs[:,:,2]>0).sum(1)<3)]=0
    assert np.isfinite(results).all()
    return results
