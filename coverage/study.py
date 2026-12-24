"""Simulation-only calibration and frozen replay from coverage/."""
import sys,contextlib,csv
sys.path.insert(0,'../contrast')
from compare import inputs,missions,save,np,Path,json,hashlib,logp,pool
off=np.array([[0,0],[20,0],[-20,0],[0,20],[0,-20]])
test=[2,4,6,8,10,11]
arms={'sky':(0,1),'center64':(2,1),'center':(0,1),'equal':(4,5),'multi64':(2,5),'plain':(1,5),'shift':(3,5),'multi':(0,5)}
def load(m):
    d=dict(np.load(f'result{m}.npz'))
    P=d['P'].astype(float)
    if m<15:
        g=np.arange(96).reshape(8,12)
        y=np.arange(8)//2
    else:
        with contextlib.chdir('../contrast'):p,_,g,y=inputs(m)
        np.testing.assert_allclose(p,P,rtol=1e-6)
    assert np.array_equal(np.concatenate(g),d['order'])
    return P[...,0],g,y,d
def infer(data,key,w):
    sky,g,y,d=data
    col,n=arms[key]
    v=d['scores'][...,:n,col].astype(float)
    if key=='sky':w=0
    modes=np.logaddexp.reduce(2*sky[...,None]+w*v,axis=2)
    modes[sky.max((1,2))<=0]=0
    z=pool(modes,g)
    q=logp(z[np.arange(len(y)),y])
    return logp(np.logaddexp.reduce(z,2)-np.log(n)),np.exp(q)@off[:n]

def fit():
    sets=[load(m) for m in [7,9]]
    grid=[]
    for w in [0,.125,.25,.5,1,2,4,8,16,32]:
        loss=[];error=[]
        for data in sets:
            z,c=infer(data,'multi',w)
            loss.extend(-z[np.arange(len(z)),data[2]]/np.log(2))
            error.extend(np.linalg.norm(c-data[3]['truth'],axis=1))
        grid.append([float(np.mean(loss)),float(np.mean(error)),w])
    return dict(weight=min(grid)[2],position=min(grid,key=lambda a:a[1])[2],grid=grid)

def evaluate(cfg):
    rows=[];geo=[];counts=[]
    for m in test+missions:
        data=load(m)
        _,g,y,d=data
        if m<15:
            for arm in ['center64','center','equal','multi64','multi']:
                col,n=arms[arm]
                for i in range(len(g)):
                    counts.append(dict(region=m,index=i,method=arm,**{k:int(d[k+('sparse' if col==2 else 'equal' if col==4 else 'dense')][i,:n].sum()) for k in ['eligible','visible','correct']}))
        for arm in arms:
            z,c=infer(data,arm,cfg['weight'])
            pred=z.argmax(1)
            pred[(z==z.max(1,keepdims=True)).sum(1)>1]=-1
            for i,s in enumerate(y):
                rows.append(dict(region=m,method=arm,index=i,truth=s,pred=pred[i],hit=int(pred[i]==s),
                    bits=-z[i,s]/np.log(2),confidence=np.exp(z[i]).max(),brier=((np.exp(z[i])-np.eye(len(z[i]))[s])**2).sum()))
            if m<15:
                for label,w in [('retrieval',cfg['weight']),('position',cfg['position'])]:
                    _,c=infer(data,arm,w)
                    for i,e in enumerate(np.linalg.norm(c-d['truth'],axis=1)):
                        geo.append(dict(region=m,index=i,method=arm,weight=label,error=e))
    save('predictions',rows);save('counts',counts);save('errors',geo)
    summary=[]
    for arm in arms:
        for ms in [test,[15],[16],[17],missions]:
            a=[r for r in rows if r['method']==arm and r['region'] in ms]
            summary.append(dict(method=arm,regions='-'.join(map(str,ms)),hits=sum(r['hit'] for r in a),
                 **{k:np.mean([r[k] for r in a]) for k in ['bits','confidence','brier']}))
    save('summary',summary)
if __name__=='__main__':
    if sys.argv[1:]==['fit']:
        c=fit()
        print(c)
        Path('config.json').write_bytes((json.dumps(c,indent=2)+'\n').encode())
    else:
        for line in Path('freeze.sha256').read_text().splitlines():
            h,f=line.split('  ')
            assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
        evaluate(json.load(open('config.json')))
