"""Predictive log gain and calibration audits. Runs from robust_evidence/."""
from predictive import *
def verify():
    for path in ['freeze.sha256','../relief_limits/freeze.sha256','../joint_gp/freeze.sha256',
                 '../ground_gp/freeze.sha256','../structure/freeze.sha256']:
        for line in Path(path).read_text().splitlines():
            h,name=line.split('  ')
            assert hashlib.sha256((Path(path).parent/name).read_bytes()).hexdigest()==h,name

def record(e,name,z):
    p=logp(z)
    i=e['truth'];neg=e['nearest']
    k=int(z.argmax()) if (abs(z-z.max())<1e-9).sum()==1 else -1
    pair=z[i]-z[neg]
    other=np.delete(z,i)
    return dict(region=e['region'],group=e['group'],domain=e['domain'],method=name,truth=i,
                pred=k,hit=int(k==i),n=len(p),bits=-p[i]/np.log(2),gain=np.log2(len(p))+p[i]/np.log(2),
                confidence=np.exp(p.max()),brier=((np.exp(p)-np.eye(len(p))[i])**2).sum(),
                nearest=neg,margin=pair,pair_bits=np.logaddexp(0,-pair)/np.log(2),
                all_pair_bits=np.logaddexp(0,other-z[i]).mean()/np.log(2))
def simulated_pair(entry,e,cfg):
    # Compare the fixed center alternative under the model, conditional on templates.
    rng=np.random.default_rng(62100+entry['m']*100+entry['j'])
    rng2=np.random.default_rng(62900+entry['m']*100+entry['j'])
    rows=[]
    diff=entry['H'][5*e['truth']]-entry['H'][5*e['nearest']]
    for tau in sorted(set([0]+[v[1] for v in cfg['models'].values()])):
        y,A,_=transform(entry,tau)
        for k,v in dict(nominal=[0,0,1,['normal',1,0]],**cfg['models']).items():
            _,t,gain,p=v
            if tau!=t:continue
            shift=gain*A@diff
            kind,sd,df=p
            if kind=='normal':expected=.5*(1+erf(np.linalg.norm(shift)/sd/np.sqrt(8)))
            elif not np.any(shift):expected=.5
            else:
                noise=sd*(rng.standard_t(df,(256,len(y))) if kind=='student' else
                        rng.normal(size=(256,len(y)))*np.where(rng2.random((256,len(y)))<df,10,1))
                v=(logpdf(noise,p)-logpdf(noise+shift,p)).sum(1)
                expected=np.mean(np.where(abs(v)<1e-9,.5,v>0))
            s=e['channels'][k][0][:,0]
            margin=s[e['truth']]-s[e['nearest']]
            rows.append(dict(region=e['region'],group=e['group'],domain=e['domain'],method=k,
               expected=expected,win=.5 if abs(margin)<1e-9 else float(margin>0),density=e['channels'][k+'_density'],
               null=e['channels'][k+'_null'],tracks=e['count']))
    return rows

def run():
    verify()
    cfg=json.load(open('config.json'))
    pred=[];pairs=[]
    for m in test+real:
        for entry in entries(m):
            e=features(entry,cfg['models'])
            pairs.extend(simulated_pair(entry,e,cfg))
            pred.append(record(e,'pivot',e['U'].max(1)))
            for k in methods:
                ts=cfg['settings'][k]['best']
                pred.append(record(e,k+'_raw',e['channels'][k][0][:,0]))
                for j,tag in enumerate(['cal','robust','fusion','guard']):
                    z=distributions(e,k,ts[j])[int(j>=2)]
                    pred.append(record(e,k+'_'+tag,z))
                pred.append(record(e,k+'_reverse',distributions(e,k,ts[1],True)[0]))
                pred.append(record(e,k+'_forced',distributions(e,k,1.)[1]))
            del entry
        print(m,flush=True)
    save('predictions',pred);save('pair_model',pairs)
if __name__=='__main__':run()
