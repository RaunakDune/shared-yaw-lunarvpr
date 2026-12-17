"""Re-extract image scores on joshi. One visible GPU. No training or repository writes."""
from pathlib import Path
import sys,copy,torch,json,numpy as np
from PIL import Image
G=Path.home()/'galatea'; repo=G/'galatea-lunar-vpr'
sys.path.insert(0,str(repo/'src'))
import nets,aggregators as ag
assert torch.cuda.device_count()==1
torch.set_grad_enabled(False)
ds=nets.DinoSalad().cuda().eval()
bb=ds.model
heads={}
def head(R,h):
    h.load_state_dict(torch.load(R/'head.pt',map_location='cpu',weights_only=True))
    return h.cuda().eval()
for tag,folder in [('v2nv','audit_exp/runs/ft1e-4_v2_netvlad_s0'),('v2ot','audit_exp/runs/ft1e-4_v2_lam0_s0')]:
    R=G/folder
    model=copy.deepcopy(bb)
    weights=torch.load(R/'backbone_ft.pt',map_location='cpu',weights_only=True)
    assert set(weights)=={k for k in model.state_dict() if k.startswith(('blocks.8.','blocks.9.','blocks.10.','blocks.11.','norm.'))}
    model.load_state_dict(weights,strict=False)
    h=ag.NetVLADHead() if tag.endswith('nv') else ag.OTHead(mode='softmax')
    heads[tag]=(model,head(R,h))
def tokens(z,b):
    for l in b.blocks[8:]:z=l(z)
    z=b.norm(z)
    return z[:,1:].transpose(1,2).reshape(len(z),768,15,20),z[:,0]
import time
nv='--nv' in sys.argv
for seed in [901,2101,2102,2103,2104,1001,1002,1003,*range(3101,3109)][int(sys.argv[1])::2]:
    out=Path(f'n{seed}.npz' if nv else f'f{seed}.npz')
    if out.exists():continue
    d=(G/'data_v2' if seed<2000 else Path('additional'))/('val' if seed==901 else 'test')/f't{seed}'
    for _ in range(300):
        if (d/'meta.json').exists(): break
        time.sleep(4)
    print(seed,'start')
    m=json.load(open(d/'meta.json')); rows=m['db']+m['q']; n=len(m['db'])
    data={}
    for i in range(0,len(rows),32):
        imgs=[np.array(Image.open(d/a['file'])) for a in rows[i:i+32]]
        z=bb.prepare_tokens_with_masks(nets.to_rgb_tensor(imgs,(210,280)).cuda())
        for l in bb.blocks[:8]:z=l(z)
        y={} if nv else {'zs':ds.agg(tokens(z,bb))}
        for k,(model,h) in heads.items():
            if nv and k!='v2nv': continue
            t=tokens(z,model)
            y[k]=h(t)
            if k==('v2nv' if nv else 'v2ot'):
                bands=torch.stack([t[0][:,:,l:r].mean(2) for l,r in [(3,5),(5,7),(7,10),(10,15)]],1)
                data.setdefault('bands',[]).append(bands.transpose(2,3).half().cpu().numpy())
        for k,x in y.items():data.setdefault(k,[]).append(x.cpu().numpy())
        img=np.stack(imgs).astype('f')
        mask=(img[:,:-1]+img[:,1:])>22
        data.setdefault('edge',[]).append(np.argmax(mask,axis=1).astype('f')+(img[:, :-1][np.arange(len(img))[:,None],np.argmax(mask,axis=1),np.arange(320)]<10))
    A={k:np.concatenate(x) for k,x in data.items()}
    np.savez(out,**{k:x[n:]@x[:n].T for k,x in A.items() if k in y},edge=A['edge'],bands=A['bands'],
        poses=np.array([[r['x'],r['y'],r['yaw']] for r in rows]),cond=np.array([r['cond'] for r in m['q']]))
    print(seed,'done')



