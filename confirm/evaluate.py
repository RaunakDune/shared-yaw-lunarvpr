"""Frozen replay and station-cluster bootstrap."""
from planner import *
sets=dict(sim=old.test[:3],Apollo=old.test[3:6],prior=old.test[6:],fresh=fresh)
rules=['six','threshold','stable','vote','confirm']
def summary(rows,c):
    table=[]
    groups={**sets,**{m:[m] for m in old.test[3:6]}}
    for key,blocks in groups.items():
        for angle in ([0,.15,.45,.85] if key in ['prior','fresh'] else [0]):
            for method in methods:
                a=[r for r in rows if r['block'] in blocks and r['method']==method and (not angle or r['elevation']==angle)]
                for rule in rules:
                    s=[r for r in a if accepted(r,c['threshold'],rule)]
                    hits=sum(r['truth']==r['final'] for r in s)
                    table.append(dict(area=key,el=angle,method=method,rule=rule,n=len(a),issued=len(s),right=hits,
                           errors=len(s)-hits,coverage=len(s)/len(a),risk=1-hits/len(s) if s else '',
                           **{k:np.mean([r[k] for r in a]) for k in ['valid','usable','forecast_brier','bits','brier']}))
    save('summary',table)
def paired(rows,c):
    rng=np.random.default_rng(8135)
    out=[]
    for key,blocks in sets.items():
        for rule in ['six','confirm']:
            for ref in ['dark','opposite','reserve','free','active','space']:
                a=[];boot=np.zeros((20000,3))
                for b in blocks:
                    def arm(m):return [r for r in rows if r['block']==b and r['method']==m]
                    x=arm('terrain');y=arm(ref)
                    assert [(r['group'],r['truth']) for r in x]==[(r['group'],r['truth']) for r in y]
                    def metrics(r):
                        sel=accepted(r,c['threshold'],rule)
                        return np.array([int(sel and r['truth']==r['final']),int(sel and r['truth']!=r['final'])])
                    d=np.array([metrics(u)-metrics(v) for u,v in zip(x,y)])
                    ids=np.array([r['truth'] for r in x])
                    a.extend(d.tolist())
                    unit=np.stack([np.c_[d,np.ones(len(d))][ids==j].sum(0) for j in np.unique(ids)])
                    boot+=unit[rng.integers(len(unit),size=(len(boot),len(unit)))].sum(1)
                for i,k in enumerate(['correct','incorrect']):
                    lo,hi=np.percentile(boot[:,i]/boot[:,2],[2.5,97.5])
                    out.append(dict(area=key,rule=rule,metric=k,ref=ref,difference=np.mean(a,0)[i],lo=lo,hi=hi))
    save('paired',out)
if __name__=='__main__':
    for line in Path('freeze.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    c=json.load(open('config.json'))
    rows=[r for m in regions for r in runblock(m,c,methods)]
    save('decisions',rows)
    summary(rows,c);paired(rows,c)
