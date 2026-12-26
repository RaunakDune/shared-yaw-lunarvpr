"""Frozen comparison. Run from verify/."""
from pair import *
modes=['bridge','strict','partial','ungated','none','fitted','imu0','imu1','imu5','imu10']
def check():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,f=line.split('  ')
        assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
def evaluation():
    check()
    c=json.load(open('config.json'))
    rows=[]
    for b in pl.regions:
        for r in cases(b):
            for scheme in ['pair','all']:
                for mode in modes:
                    if mode.startswith('imu') and b in sets['Apollo']:continue
                    a=inspect_case(r,c,scheme,mode)
                    a['issued']=int(a['eligible'] and a['confidence']>=c['threshold'])
                    rows.append(a)
    save('predictions',rows)
    stats=[]
    for key,blocks in {**sets,**{m:[m] for m in sets['Apollo']}}.items():
        for scheme in ['pair','all']:
            for mode in modes:
                for el in ([0,.15,.45,.85] if key.startswith('south') else [0]):
                    a=[r for r in rows if r['scheme']==scheme and r['mode']==mode and r['block'] in blocks and (el==0 or r['angle']==el)]
                    if not a:continue
                    yes=[r for r in a if r['issued']]
                    stats.append(dict(area=key,scheme=scheme,mode=mode,sun=el,n=len(a),fixes=len(yes),
                       wrong=sum(1-r['right'] for r in yes),stations=len(set((r['block'],r['truth']) for r in yes)),
                       **{k:sum(r[k] for r in a) for k in ['usable','ready','complete','hit','eligible']},
                       **{k:np.mean([r[k] for r in a]) for k in ['cost','bits','brier']}))
    save('summary',stats)
    rng=np.random.default_rng(9616)
    contrasts=[]
    for key,blocks in sets.items():
        for s,m in [('all','bridge'),('pair','strict'),('pair','none'),('pair','fitted'),('pair','imu1')]:
            if m=='imu1' and key=='Apollo':continue
            sample=np.zeros((20000,4));values=[]
            for b in blocks:
                def arm(scheme,mode):return [r for r in rows if r['block']==b and r['scheme']==scheme and r['mode']==mode]
                def vector(r):return np.array([r['hit'],r['issued']*r['right'],r['issued']*(1-r['right'])])
                x=arm('pair','bridge');y=arm(s,m)
                assert [r['group'] for r in x]==[r['group'] for r in y]
                delta=np.stack([vector(i)-vector(j) for i,j in zip(x,y)])
                values.extend(delta)
                ids=np.array([i['truth'] for i in x])
                u=np.stack([np.c_[delta,np.ones(len(delta))][ids==j].sum(0) for j in np.unique(ids)])
                sample+=u[rng.integers(len(u),size=(len(sample),len(u)))].sum(1)
            lo,hi=np.percentile(sample[:,:3]/sample[:,3:],[2.5,97.5],axis=0)
            for j,label in enumerate(['six_frame_accuracy','correct_per_attempt','wrong_per_attempt']):
                contrasts.append(dict(area=key,scheme=s,ref=m,metric=label,estimate=np.mean(values,0)[j],lower=lo[j],upper=hi[j]))
    save('paired',contrasts)
if __name__=='__main__':evaluation()
