"""Regenerate map supervision and retain dense frozen descriptors. Run from dense/."""
import sys,hashlib
sys.path[:0]=['../semantic','.']
from pathlib import Path
from multiprocessing import Pool
import numpy as np,cv2,torch
import torch.nn.functional as F
from measure import tr
out=Path('../dense_learning')
source=Path('../contrast')
cv2.setNumThreads(1)
def station(j):
    S=tr.Surface(*tr.grid(j),query=True)
    rng=np.random.default_rng(63810+100*m+j)
    target=[];poses=[];lights=[]
    for y in range(0,360,15):
        for k in range(4 if m in [0,2,4,6] else 2):
            if k<2:
                pose=(y,-10,0)
                sun=tr.sun(90+180*k,17)
            else:
                pose=(y+rng.uniform(-5,5),rng.uniform(-18,0),rng.uniform(-12,12))
                sun=tr.sun(rng.uniform(0,360),rng.uniform(6,40))
                rng.normal(0,6,(224,224));rng.uniform(.94,1.06)
            d,_,n=S.view(pose,tr.F,16)
            t=np.concatenate([(d>0)[...,None],np.log1p(d)[...,None]/11,n],-1)
            target.append(t)
            poses.append(pose)
            lights.append(sun)
    return np.array(target,'f'),np.array(poses,'f'),np.array(lights,'f')

def prepare(m):
    tr.setup(m)
    with Pool(4) as pool:t,p,l=zip(*pool.map(station,range(len(tr.positions))))
    T=np.concatenate(t)
    raw=np.load(source/f'raw{m}.npz')
    old=raw['T']
    error=abs(T[...,1].reshape(len(T),4,4,8,2).mean((2,4))-old).mean()
    print('target',m,T.shape,error,flush=True)
    assert error<.06
    np.savez(out/f'target{m}.npz',T=T,pose=np.concatenate(p),light=np.concatenate(l))

@torch.no_grad()
def encode(ms):
    path=source/'dino.pth'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='b938bf1bc15cd2ec0feacfe3a1bb553fe8ea9ca46a7e1d8d00217f29aef60cd9'
    D=torch.load(path,map_location='cuda',weights_only=True)
    pos=D['pos_embed']
    p=pos[:,1:].reshape(1,37,37,384).permute(0,3,1,2)
    p=F.interpolate(p,scale_factor=(16.1/37,16.1/37),mode='bicubic',align_corners=False)
    pos=torch.cat([pos[:,:1],p.flatten(2).transpose(1,2)],1)
    def norm(x,name):
        return F.layer_norm(x,(384,),D[name+'.weight'],D[name+'.bias'],1e-6)
    def lin(x,name):
        return F.linear(x,D[name+'.weight'],D[name+'.bias'])
    def vit(im):
        x=torch.tensor(im,device='cuda',dtype=torch.float32)[:,None]/255
        x=(x-x.new_tensor([.485,.456,.406])[None,:,None,None])/x.new_tensor([.229,.224,.225])[None,:,None,None]
        x=F.conv2d(x,D['patch_embed.proj.weight'],D['patch_embed.proj.bias'],stride=14)
        x=torch.cat([D['cls_token'].expand(len(x),-1,-1),x.flatten(2).transpose(1,2)],1)+pos
        for j in range(12):
            b=f'blocks.{j}.'
            q,k,v=lin(norm(x,b+'norm1'),b+'attn.qkv').reshape(len(x),257,3,6,64).permute(2,0,3,1,4)
            a=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(len(x),257,384)
            x=x+lin(a,b+'attn.proj')*D[b+'ls1.gamma']
            x=x+lin(F.gelu(lin(norm(x,b+'norm2'),b+'mlp.fc1')),b+'mlp.fc2')*D[b+'ls2.gamma']
        x=norm(x,'norm')
        return x[:,1:].half().cpu().numpy()
    for m in ms:
        raw=np.load(source/f'raw{m}.npz')
        X=np.concatenate([raw['images'],raw['query']])
        z=np.concatenate([vit(X[i:i+48]) for i in range(0,len(X),48)])
        ref=np.load(source/f'tokens{m}.npz')['patch']
        err=abs(z.reshape(len(X),4,4,8,2,384).mean((2,4),dtype='f')-ref).mean()
        assert err<.002
        np.save(out/f'patch{m}.npy',z)
        print('features',m,z.shape,err,flush=True)

if __name__=='__main__':
    ms=list(map(int,sys.argv[1:]))
    for m in ms:prepare(m)
    encode(ms)
