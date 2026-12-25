"""Post-freeze reflection diagnostic with unchanged axial weights."""
from transport import *
@torch.no_grad()
def check(m):
    p=gpu(json.load(open('learned.json'))['weights'])
    p[1::2]=0;p/=p.sum()
    a,w=build(m,True)
    v=torch.cat([logits(x,y,p) for x,y in zip(a.split(96),w.split(96))])
    np.savez_compressed(f'flip{m}.npz',axial=v.cpu().numpy())
    print(m,flush=True)
for m in [1,3,5,7,15,16,17]:check(m)
