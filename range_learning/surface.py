"""Dense first-hit reconstruction. Run from dense/ on the source archive."""
import sys,hashlib
sys.path[:0]=['../observability','.']
from pathlib import Path
from multiprocessing import Pool
import numpy as np,cv2,torch
import torch.nn.functional as F
import terrain_bank as tb
from terrain_bank import tr,sample
out=Path('../range_learning')
source=Path('../contrast')
cv2.setNumThreads(1)
def render(Z,s,origin,far,poses,lights):
    x,y=origin
    eye=sample(Z,s,np.array([x]),np.array([y]))[0]+1.6
    r=np.geomspace(.4,800,300)
    if far is not None:r=np.r_[r,np.arange(850,45001,50)]
    phi=np.arange(1440)*np.pi/720
    levels=np.deg2rad(np.arange(-650,401)*.1)
    blocks=[]
    for a in np.array_split(phi,8):
        east=x+np.sin(a[:,None])*r
        north=y+np.cos(a[:,None])*r
        h=sample(Z,s,east[:,:300],north[:,:300])
        if far is not None:h=np.c_[h,sample(far,50,east[:,300:],north[:,300:])]
        slope=np.arctan2((tr.R+h)*np.cos(r/tr.R)-tr.R-eye,(tr.R+h)*np.sin(r/tr.R))
        prefix=np.maximum.accumulate(slope,axis=1)
        idx=np.stack([np.searchsorted(v,levels) for v in prefix])
        k=idx.clip(1,len(r)-1)
        row=np.arange(len(a))[:,None]
        lo=slope[row,k-1];hi=slope[row,k]
        f=((levels-lo)/np.maximum(hi-lo,1e-10)).clip(0,1)
        blocks.append(np.where(idx<len(r),r[k-1]+f*(r[k]-r[k-1]),0))
    atlas=np.concatenate(blocks).T.astype('f')
    def normals(z,st):
        u,v=np.gradient(cv2.GaussianBlur(z,(0,0),.6),st)
        return np.stack([-v,u,np.ones_like(u)],-1)
    near=normals(Z,s)
    if far is not None:regional=normals(far,50)
    ims=[];depth=[]
    u=(np.arange(224)+.5-112)*512/224/tr.F
    X,Y=np.meshgrid(u,-u)
    rays=np.stack([X,Y,np.ones_like(X)],2)
    for p,lamp in zip(poses,lights):
        east,up,north=np.moveaxis(rays@tr.rotation(*p).T,2,0)
        a=np.arctan2(east,north)
        e=np.rad2deg(np.arctan2(up,np.hypot(east,north)))
        d=atlas[np.rint(e*10+650).astype(int).clip(0,1050),np.rint(a*720/np.pi).astype(int)%1440]
        X1=x+d*np.sin(a);Y1=y+d*np.cos(a)
        n=tr.remap(near,len(Z)//2+X1/s,len(Z)//2-Y1/s)
        if far is not None:
            b=tr.remap(regional,len(far)//2+X1/50,len(far)//2-Y1/50)
            n=np.where((d<=800)[:,:,None],n,b)
        n[:,:,0]+=X1/tr.R;n[:,:,1]+=Y1/tr.R
        n/=np.linalg.norm(n,axis=2,keepdims=True).clip(.0001)
        ims.append(np.where(d>0,18+210*(n@lamp).clip(0)**.72,0).astype('uint8'))
        depth.append(d)
    return np.stack(ims),np.stack(depth),eye

def station(j):
    if m>=15:
        Z,s,far,coverage=tb.apollo(j)
        origin=np.zeros(2)
    else:
        Z,s,far,coverage=grid,step,None,1.
        origin=xy[j]
    P=np.array([[y,-10,0] for y in range(0,360,15) for k in range(2)])
    L=np.stack([tr.sun(a,17) for a in [90,270]]*24)
    I,D,eye=render(Z,s,origin,far,P,L)
    data=dict(im=I,depth=D[::2,7::14,7::14],coverage=coverage)
    if m<15:
        rng=np.random.default_rng(13904+100*m+j)
        T=[]
        for length in [8.,30.]:
            az=rng.uniform(0,2*np.pi)
            dx,dy=length*np.sin(az),length*np.cos(az)
            yaw=rng.uniform(0,360)
            poses=np.stack([(yaw+np.arange(12)*30+rng.uniform(-2,2,12))%360,
                 rng.uniform(-18,-3,12),rng.uniform(-12,12,12)],1)
            sun=np.tile(tr.sun(rng.uniform(0,360),rng.uniform(6,36)),(12,1))
            X,R,h=render(query,s,origin+[dx,dy],None,poses,sun)
            X=(255*(X/255.)**rng.uniform(.75,1.25)+rng.normal(0,5,X.shape)).clip(0,255).astype('uint8')
            T.append((X,R,poses,np.tile([dx,h-eye,dy],(12,1))))
        data.update(dict(zip(['q','range','pose','center'],map(np.concatenate,zip(*T)))))
    return data

def make(m):
    global grid,step,xy,query
    if m<15:
        d=np.load(f'../neighborhoods/block{m}.npz')
        xy=d['xy'];step=int(d['step'])
        src=np.load('../neighborhoods/'+str(d['site'])+'.npz')['z']
        assert hashlib.sha256(src.tobytes()).hexdigest()==str(d['digest'])
        rng=np.random.default_rng(56294+m)
        rng.uniform(0,2*np.pi);rng.uniform(-15,15,(24,2))
        grid=tb.noise(src,step,rng)
        query=tb.noise(src,step,rng)
        ids=[1,4,7,10]
    else:
        tb.m=m
        tr.setup(m)
        ids=range(len(tr.positions))
    with Pool(4) as pool:results=pool.map(station,ids)
    arrays={k:np.stack([a[k] for a in results]) for k in results[0]}
    assert all(np.isfinite(a).all() for a in arrays.values())
    np.savez(out/f'surface{m}.npz',**arrays)
    print('render',m,arrays['im'].shape,min(arrays['coverage']),flush=True)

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
        d=np.load(out/f'surface{m}.npz')
        X=d['im'].reshape(-1,224,224)
        if m<15:X=np.concatenate([X,d['q'].reshape(-1,224,224)])
        z=np.concatenate([vit(X[i:i+48]) for i in range(0,len(X),48)])
        np.save(out/f'X{m}.npy',z)
        print('encoded',m,z.shape,flush=True)
if __name__=='__main__':
    ms=list(map(int,sys.argv[1:]))
    for m in ms:make(m)
    encode(ms)
