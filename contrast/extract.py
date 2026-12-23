"""Run in dense/ with the original terrain and masked study inputs."""
import sys,hashlib
sys.path[:0]=['../semantic','.']
from pathlib import Path
from multiprocessing import Pool
import numpy as np, cv2, torch
import torch.nn.functional as F
import collect as c
from measure import tr
import sweep_links as links
out=Path('../contrast')
cv2.setNumThreads(1)
def station(j):
    S=tr.Surface(*tr.grid(j),query=True)
    rng=np.random.default_rng(63810+100*m+j)
    images=[];targets=[]
    for y in range(0,360,15):
        for k in range(4 if m in [0,2,4,6] else 2):
            if k<2:
                pose=(y,-10,0)
                sun=tr.sun(90+180*k,17)
            else:
                pose=(y+rng.uniform(-5,5),rng.uniform(-18,0),rng.uniform(-12,12))
                sun=tr.sun(rng.uniform(0,360),rng.uniform(6,40))
            depth,_,norm=S.view(pose,tr.F,224)
            light=np.maximum(norm@sun,0)
            image=np.where(depth>0,18+210*light**.72,0).astype('uint8')
            if k>=2:
                noise=rng.normal(0,6,image.shape)
                image=(image.astype(float)**rng.uniform(.94,1.06)+noise).clip(0,255).astype('uint8')
            images.append(image)
            targets.append(cv2.resize(np.log1p(depth)/11,(8,4),interpolation=cv2.INTER_AREA))
    return np.array(images),np.array(targets)

def query(m):
    ref=np.load(f'../semantic/scene{m}.npz')
    if m<8:
        ims=np.load(f'../semantic/light{m}.npy',mmap_mode='r')[m//2]
        grids=np.tile([255.5,255.5,tr.F/6,-1],(144,1))
    else:
        ims,_,_=links.d.data(m)
        assert hashlib.sha256(ims.tobytes()).hexdigest()==str(ref['pixels'])
        grids=ref['grids'][0]
    masked=[cv2.inpaint(a,c.mask_grid(grid,'grid'),3,cv2.INPAINT_NS) for a,grid in zip(ims,grids)]
    assert len(masked)==len(ims)
    return np.stack([cv2.resize(a,(224,224),interpolation=cv2.INTER_AREA) for a in masked])

def prepare(m):
    tr.setup(m)
    with Pool(4) as pool:im,T=zip(*pool.map(station,range(len(tr.positions))))
    np.savez(out/f'raw{m}.npz',images=np.concatenate(im),T=np.concatenate(T),query=query(m))
    print('render',m,len(im),flush=True)

@torch.no_grad()
def encode(ms):
    path=out/'dino.pth'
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
        patch=x[:,1:].reshape(len(x),4,4,8,2,384).mean((2,4))
        return x[:,0].cpu().numpy(),patch.half().cpu().numpy()
    for m in ms:
        raw=np.load(out/f'raw{m}.npz')
        X=np.concatenate([raw['images'],raw['query']])
        cls,patch=zip(*(vit(X[i:i+48]) for i in range(0,len(X),48)))
        np.savez(out/f'tokens{m}.npz',cls=np.concatenate(cls),patch=np.concatenate(patch),T=raw['T'])
        print('encoded',m,len(X),flush=True)

if __name__=='__main__':
    ms=list(map(int,sys.argv[2:]))
    if sys.argv[1]=='render':
        for m in ms:prepare(m)
    else:encode(ms)
