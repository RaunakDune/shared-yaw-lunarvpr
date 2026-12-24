from evaluate import *
def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))
def avg(a,k):return float(np.mean([float(r[k]) for r in a]))
def audit():
    verify()
    p=read('predictions');ch=read('pair_model')
    key=lambda r:(r['region'],r['group'])
    old={key(r):r for r in read('../relief_limits/innovation')}
    ref={(r['region'],r['group'],r['method']):r for r in read('../relief_limits/decisions')}
    for r in p:
        if r['domain']!='original':continue
        assert int(r['nearest'])==int(old[key(r)]['nearest'])
        control={'pivot':'pivot','nominal_raw':'prior_only','nominal_forced':'prior'}.get(r['method'])
        if control:
            prev=ref[key(r)+(control,)]
            np.testing.assert_allclose(float(r['bits']),float(prev['bits']),atol=1e-6)
            assert r['truth']==prev['truth']
    def select(rows,k,ms=real,domain='original'):
        return [r for r in rows if r['method']==k and int(r['region']) in ms and r['domain']==domain]
    summary=[];pairs=[]
    for ms,domain in [(test,'original'),(test,'stress'),([15],'original'),([16],'original'),([17],'original'),(real,'original')]:
        tag='-'.join(map(str,ms))
        for k in dict.fromkeys(r['method'] for r in p):
            a=select(p,k,ms,domain)
            assert len(a)==sum(12 if m<8 else [14,16,22][m-15] for m in ms)
            summary.append(dict(regions=tag,domain=domain,method=k,hits=sum(int(r['hit']) for r in a),ties=sum(int(r['pred'])<0 for r in a),
                **{t:avg(a,t) for t in ['bits','gain','confidence','brier','pair_bits','all_pair_bits']}))
        for k in dict.fromkeys(r['method'] for r in ch):
            a=select(ch,k,ms,domain)
            pairs.append(dict(regions=tag,domain=domain,method=k,**{t:avg(a,t) for t in ['expected','win','density','null','tracks']}))
    save('summary',summary);save('model_summary',pairs)
    rng=np.random.default_rng(51107)
    ci=[]
    for k in ['student_robust','fixed_cal','fixed_robust','clean_robust','bounded_robust','spatial_robust','clean_guard','clean_fusion','fixed_forced','clean_forced']:
        refk='pivot' if k.endswith(('fusion','guard','forced')) else 'uniform'
        total=np.zeros((20000,2));sample=[]
        for m in real:
            a=select(p,k,[m]);b=select(p,'pivot',[m])
            station=np.array([r['truth'] for r in a])
            z=np.array([float(r['gain']) if refk=='uniform' else float(v['bits'])-float(r['bits']) for r,v in zip(a,b)])
            sample.extend(z)
            u=np.stack([[z[station==s].sum(),(station==s).sum()] for s in np.unique(station)])
            total+=u[rng.integers(len(u),size=(len(total),len(u)))].sum(1)
        lo,hi=np.percentile(total[:,0]/total[:,1],[2.5,97.5])
        ci.append(dict(method=k,reference=refk,gain=np.mean(sample),lo=lo,hi=hi))
    save('intervals',ci)
    for r in pairs:
        if r['regions']=='15-16-17':print(r['method'],*[round(r[k],4) for k in ['expected','win','density','null']])
    for r in summary:
        if r['regions']=='15-16-17' and (r['method'].endswith(('robust','guard')) or r['method'] in ['pivot','fixed_cal','fixed_reverse','clean_reverse','fixed_forced','clean_fusion','nominal_raw','student_cal']):
            print(r['method'],r['hits'],r['ties'],*[round(r[k],5) for k in ['gain','bits','confidence','all_pair_bits']])
if __name__=='__main__':audit()
