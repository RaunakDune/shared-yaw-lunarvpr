"""Post hoc range stratification. The reference row prior only uses training simulations."""
from learn import *
import csv
def ranges(m):
    return np.load(f'surface{m}.npz')['range'][:,:,7::14,7::14].reshape(-1,16,16)
@torch.no_grad()
def main():
    train_depth=np.concatenate([ranges(m) for m in ntrain])
    row=np.array([np.median(v[(v>0)&(v<100)]) if ((v>0)&(v<100)).any() else 10
                  for v in train_depth.transpose(1,0,2)])
    rows=[]
    for m in ntest:
        gt=ranges(m)
        d=np.load(f'X{m}.npy')[-len(gt):]
        estimate=torch.expm1(init('info')(gpu(d))[1]*np.log(801)).cpu().numpy().reshape(gt.shape)
        for lo,hi in [(0,10),(10,30),(30,100),(100,800)]:
            ok=(gt>=lo)&(gt<hi)&(gt>0)
            rows.append(dict(region=m,low=lo,high=hi,n=int(ok.sum()),
                abs_error=abs(estimate-gt)[ok].sum(),bias=(estimate-gt)[ok].sum(),
                row_error=abs(row[None,:,None]-gt)[ok].sum()))
    with open('distance.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':main()
