"""Post-hoc offset consistency at the labeled candidate. Never changes predictions."""
from score_cv import *
verify()
out=[]
for tag,ms in [('calibration',train),('simulation',test),('apollo',[15,16,17])]:
    for kind in ['fits','cond']:
        rows=[]
        for m in ms:
            U,y,A,B,X=load(m,kind)
            i=np.arange(len(y))
            pos=X[i,y,:,2].reshape(-1,2,2,2)
            gap=np.linalg.norm(pos[:,:,0]-pos[:,:,1],axis=2)
            gain=(B[i,y,:,2]-B[i,y,:,0]).reshape(-1,2,2).mean(2)
            if m<12:
                src=np.load(f'../neighborhoods/block{m}.npz')
                gt=src['pos']-src['xy'][y]
                base=np.linalg.norm(gt,axis=1)
                err=np.linalg.norm(pos-gt[:,None,None,:],axis=3).mean(2)
            for j in i:
                for k in range(2):
                    rows.append((gap[j,k],gain[j,k],base[j] if m<12 else np.nan,err[j,k] if m<12 else np.nan))
        a=np.array(rows)
        for name,sel in [('within5',a[:,0]<=5),('over5',a[:,0]>5)]:
            q=a[sel]
            out.append(dict(dataset=tag,poses=kind,agreement=name,split_pairs=len(q),
                       center_error=q[:,2].mean() if m<12 else '',fit_error=q[:,3].mean() if m<12 else '',
                       held_gain=q[:,1].mean()))
with open('agreement.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n')
    w.writeheader();w.writerows(out)
