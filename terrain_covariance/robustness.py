"""Post-freeze numerical controls. No refitting, no parameter selection."""
from metrics import *
import csv

verify()
temps=json.loads(Path('temperature.json').read_text())
sensitivity=[]
coverage=[]
for m in (15,16,17):
    d=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
    sites=np.load('../TerrainPose/maps.npz')['station'] if m==15 else d['sites']
    y=np.array([list(sites).index(t) for t in d['station']])
    x=load('apollo'+str(m))
    if 'pack' in sys.argv:
        reps=np.stack([load(f'rep{m}_{r}')[:,:,3:] for r in (1,2,3)])
        np.savez_compressed(f'draws{m}.npz',scores=reps)
    other=np.load(f'draws{m}.npz')['scores']
    logs=np.concatenate([x[None,:,:,3:],other]).transpose(0,3,1,2).reshape(8,len(y),len(sites))
    def average(v):return np.logaddexp.reduce(v,axis=0)-np.log(len(v))
    assert np.allclose(average(logs[:2]),x[:,:,2])
    decisions=[]
    for n in [1,2,4,8]:
        scores=[average(logs[i:i+n]) for i in range(0,8,n)]
        decisions.append(np.stack([pred(z) for z in scores]))
    q=per(average(logs),y,temps[2])
    first=per(x[:,:,2],y,temps[2])
    ref=per(x[:,:,0],y,temps[0])
    print('64 draws',m,stats(q))
    print('visibility vs terrain changes by station',[(s,int((first[y==i,0]-ref[y==i,0]).sum())) for i,s in enumerate(sites)])
    sensitivity.append((decisions,q,first,ref,y))
    for k,model in enumerate(models):
        a=per(x[:,:,k],y,temps[k])
        for pct in [5,10,25,50,75,100]:
            n=round(len(y)*pct/100)
            threshold=np.sort(a[:,3])[-n]
            high=a[:,3]>threshold
            hits=a[high,0].sum()+(n-high.sum())*a[a[:,3]==threshold,0].mean()
            coverage.append([m,model,pct,n,hits])
with open('coverage.csv','w',newline='') as f:
    writer=csv.writer(f,lineterminator=chr(10))
    writer.writerow(['mission','model','percent','count','correct'])
    writer.writerows(coverage)
for pct in [5,10,25,50,75,100]:
    print(pct,[np.sum([r[3:] for r in coverage if r[1]==model and r[2]==pct],axis=0).tolist() for model in models])
truth=np.concatenate([r[-1] for r in sensitivity])
for j,n in enumerate([8,16,32,64]):
    p=np.concatenate([r[0][j] for r in sensitivity],axis=1)
    print(n,'hits',np.sum(p==truth,axis=1))
    if n<64:
        print('paired decision agreements',np.sum(p[::2]==p[1::2],axis=1))
q,first,ref=[np.concatenate([r[i] for r in sensitivity]) for i in [1,2,3]]
print('64 pooled',stats(q))
print('16 vs 64 agreement',sum(np.concatenate([r[0][1][0]==r[0][3][0] for r in sensitivity])))
print('NLL changes from visibility',first[:,1].mean()-ref[:,1].mean(),q[:,1].mean()-ref[:,1].mean())
rng=np.random.default_rng(20122027)
boot=np.zeros((20000,3))
for _,q,_,ref,y in sensitivity:
    grouped=np.array([[sum(y==i),*(q[y==i,:2]-ref[y==i,:2]).sum(0)] for i in np.unique(y)])
    boot+=grouped[rng.integers(len(grouped),size=(len(boot),len(grouped)))].sum(1)
print('64 vs visibility 95% station intervals',np.percentile(boot[:,1:]/boot[:,0:1],[2.5,97.5],axis=0))
