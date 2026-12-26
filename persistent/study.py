"""Train on simulation then verify a fixed manifest before scoring."""
from tracker import *
train_blocks=[0,1];cal=[2];polar=[3,4,5,6];apollo=[15,16,17]
visual=['single','sparse','half','dense']
modes=visual+['gyro','fusion2','fusion4','perfect']
def save(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def prepare(row):
    r=row.copy()
    r['idx']=np.flatnonzero(r['V'])
    p=r['P'][r['idx']].astype(float)
    r['S']=p[...,0]
    if len(p):
        r['R']=np.array([rotation(v) for v in p[...,1:].reshape(-1,3)]).reshape(*p.shape[:-1],3,3)
    return r
def motion(r,mode,c):
    T,complete,count,n,err,end=chain(r,mode,c['alpha'],c['gate'])
    cost=[];connected=0
    for u,(i,j) in enumerate(zip(r['idx'][:-1],r['idx'][1:])):
        if not all(complete[i:j]):
            cost.append(0.)
            continue
        connected+=1
        rel=T[i].T@T[j]
        pred=r['R'][u].swapaxes(-1,-2)[:,:,None]@r['R'][u+1][:,None]
        d=np.maximum(0,3-np.sum(pred*rel,axis=(-1,-2)))
        cost.append(d/(d+2-2*np.cos(np.deg2rad(10))))
    return cost,dict(images=n,updates=count,intervals=int(complete.sum()),connected=connected,
                    tracked=int(all(complete)),end_deg=end if end is not None else '',
                    interval_deg=np.mean(err) if err else '')
def score(r,cost,b,w):
    if not len(r['idx']):return np.zeros(r['P'].shape[1])
    s=r['S']*b
    h=s[0]
    for j,penalty in enumerate(cost):
        h=s[j+1]+np.logaddexp.reduce(h[:,:,None]-w*penalty,axis=1)
    return np.logaddexp.reduce(h,axis=1)/np.sqrt(len(r['keys']))
def probs(s):
    a=s-s.max();return a-np.log(np.exp(a).sum())
def loss(rows,costs,b,w):
    return float(np.mean([-probs(score(r,cost,b,w))[r['station']] for r,cost in zip(rows,costs)])/np.log(2))
def fit():
    training=[r for m in train_blocks for r in gather(m)]
    c=train(training)
    rows=[prepare(r) for m in cal for r in gather(m) if not r['texture']]
    visual_cost=[motion(r,'dense',c)[0] for r in rows]
    fused_cost=[motion(r,'fusion4',c)[0] for r in rows]
    grid=[]
    for b in [.25,.5,1.,1.5,2.]:
        for w in [0.,.5,1.,2.,4.,8.,16.]:
            grid.append([(loss(rows,visual_cost,b,w)+loss(rows,fused_cost,b,w))/2,b,w])
    c['grid']=grid
    _,c['b'],c['w']=min(grid)
    c['positive']=min(x for x in grid if x[2]>0)[2]
    c['base']=min(x for x in grid if x[2]==0)[1]
    return c
def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,p=line.split('  ')
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p
def evaluate():
    verify()
    c=json.load(open('config.json'))
    rows=[]
    for m in polar+apollo:
        for raw in gather(m):
            r=prepare(raw)
            for mode in (modes if m<10 else visual):
                cost,stats=motion(r,mode,c)
                b=c['base'] if mode=='single' else c['b']
                lp=probs(score(r,cost,b,c['w']))
                y=r['station']
                pred=lp.argmax() if (lp==lp.max()).sum()==1 else -1
                alt=probs(score(r,cost,c['b'],c['positive']))
                rows.append(dict(block=m,group=r['group'],station=y,sun=r['sun'],texture=r['texture'],
                    mode=mode,valid=len(r['idx']),pred=pred,hit=int(pred==y),bits=-lp[y]/np.log(2),
                    confidence=np.exp(lp.max()),brier=np.sum((np.exp(lp)-np.eye(len(lp))[y])**2),
                    positive_hit=int((alt>=alt[y]).sum()==1),**stats))
    save('predictions',rows)
    result=[]
    for name,ms in dict(south=polar,Apollo=apollo,A15=[15],A16=[16],A17=[17]).items():
        for sun in ([0,.15,.45,.85] if name=='south' else [0]):
            for tex in ([0,1] if name=='south' else [0]):
                for k in modes:
                    a=[x for x in rows if x['block'] in ms and x['texture']==tex and x['mode']==k and (not sun or x['sun']==sun)]
                    if not a:continue
                    end=[x['end_deg'] for x in a if x['end_deg']!='']
                    result.append(dict(area=name,sun=sun,texture=tex,mode=k,n=len(a),ties=sum(x['pred']==-1 for x in a),
                      **{key:sum(x[key] for x in a) for key in ['hit','valid','updates','intervals','connected','tracked','positive_hit']},
                      **{key:np.mean([x[key] for x in a]) for key in ['images','bits','confidence','brier']},
                      median_deg=np.median(end) if end else '',p90_deg=np.percentile(end,90) if end else ''))
    save('summary',result)
if __name__=='__main__':
    if sys.argv[1:]==['fit']:
        c=fit()
        Path('config.json').write_bytes((json.dumps(c,indent=2)+'\n').encode())
        print({k:v for k,v in c.items() if 'grid' not in k})
    else:evaluate()
