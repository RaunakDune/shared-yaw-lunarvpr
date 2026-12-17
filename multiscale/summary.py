"""Supplementary station-level checks and paired recall chart, after freezing."""
import csv,json
from pathlib import Path
import numpy as np
import ms_eval as m

cfg=json.loads(Path('ms.json').read_text())
m.verify()

def compare(data):
    rng=np.random.default_rng(911)
    boot=np.zeros((20000,2))
    for a,y in data:
        delta=a['full'][:,0]-a['base'][:,0]
        group=np.array([[delta[y==i].sum(),(y==i).sum()] for i in np.unique(y)])
        boot+=group[rng.integers(len(group),size=(len(boot),len(group)))].sum(1)
    mean=100*np.concatenate([a['full'][:,0]-a['base'][:,0] for a,y in data]).mean()
    low,high=np.percentile(100*boot[:,0]/boot[:,1],[2.5,97.5])
    return mean,low,high

def rows(tag,a,y):
    if tag<8:labels=[f'B{tag}-{i:02d}' for i in range(12)]
    else:
        folder=Path('../TerrainPose' if tag==15 else f'../apollo{tag}')
        labels=np.load(folder/'maps.npz')['station']
    for i,label in enumerate(labels):
        ix=y==i
        yield [label,int(ix.sum()),*[int(a[k][ix,0].sum()) for k in cfg],
               round(a['base'][ix,1].mean(),6),round(a['full'][ix,1].mean(),6)]

def chart(items):
    lines=['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="418" viewBox="0 0 840 418">',
           '<title>Difference in correct station retrieval, full minus native dense model</title>',
           '<rect width="100%" height="100%" fill="#fafaf8"/>',
           '<g font-family="Arial, sans-serif" fill="#192f40">']
    def label(x,y,t,size=15,anchor='start',bold=400):
        lines.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{bold}">{t}</text>')
    label(22,36,'Does the multiscale model recover more stations?',23,bold=700)
    label(22,62,'Recall@1 difference in percentage points relative to the single-position dense model')
    limit=max(5,int(np.ceil(max(abs(v) for name,a in items for v in a)/5)*5))
    def x(v):return 388+210*v/limit
    for tick in np.arange(-limit,limit+1,5):
        color='#728997' if tick==0 else '#dfe5e9'
        lines.append(f'<path d="M{x(tick)} 90 V333" stroke="{color}"/>')
        label(x(tick),355,f'{tick:+d}' if tick else '0',14,'middle')
    for i,(name,(mean,lo,hi)) in enumerate(items):
        y=113+49*i
        color='#8d441c' if mean<0 else '#006c72'
        label(22,y+5,name,16,bold=700 if i==4 else 400)
        lines.append(f'<path d="M{x(lo)} {y} H{x(hi)}" stroke="{color}" stroke-width="3"/>')
        lines.append(f'<circle cx="{x(mean)}" cy="{y}" r="6" fill="{color}"/>')
        label(816,y+5,f'{mean:+.2f}  [{lo:+.2f}, {hi:+.2f}]',15,'end')
    label(22,392,'Bars show 95% intervals from resampling stations within each simulated region or mission.',14)
    Path('comparison.svg').write_bytes(('\n'.join(lines+['</g></svg>'])+'\n').encode())

def main():
    sim=[m.evaluate(t,cfg) for t in (1,3,5,7)]
    real=[m.evaluate(t,cfg) for t in (15,16,17)]
    items=[('Simulation',compare(sim))]
    items+=[(f'Apollo {t}',compare([a])) for t,a in zip([15,16,17],real)]
    items.append(('Apollo pooled',compare(real)))
    chart(items)
    with open('stations.csv','w',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow(['station','queries',*cfg,'base_nll','full_nll'])
        for t,(a,y) in zip([1,3,5,7,15,16,17],sim+real):out.writerows(rows(t,a,y))
    for name,a in items:print(name,np.round(a,3))
    for label,data in [('simulation',sim),('Apollo',real)]:
        for method in ['base','full']:
            recalls=[a[method][y==i,0].mean() for a,y in data for i in np.unique(y)]
            print(label,method,'station macro recall',round(np.mean(recalls),5))


def paired_metrics(data,method,reference):
    """Recompute bin totals within each station bootstrap replicate."""
    rng=np.random.default_rng(911)
    def bins(x):
        h,l,b,c,t=x.T
        return np.r_[len(h),h.sum(),l.sum(),b.sum(),
                     np.bincount(np.minimum(9,(10*c).astype(int)),weights=c-t,minlength=10)]
    total=np.zeros((20000,2,14))
    for a,y in data:
        groups=np.array([[bins(a[m][y==i]) for m in (method,reference)] for i in np.unique(y)])
        total+=groups[rng.integers(len(groups),size=(len(total),len(groups)))].sum(1)
    stats=np.concatenate([total[:,:,1:4],abs(total[:,:,4:]).sum(2,keepdims=True)],2)/total[:,:,:1]
    print(method,'minus',reference,'recall, log loss, Brier, ECE intervals',
          np.round(np.percentile(stats[:,0]-stats[:,1],[2.5,97.5],axis=0),5))

if __name__=='__main__':
    main()
    data=[m.evaluate(t,cfg) for t in (15,16,17)]
    for left,right in [('full','base'),('full','position'),('position','base'),
                       ('skyPosition','sky'),('uniform','position'),('full','uniform')]:
        paired_metrics(data,left,right)
