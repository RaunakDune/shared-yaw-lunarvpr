"""Checks and exploratory paired diagnostics. No policy changes."""
from evaluate import verify,save
from policy import *

def read(name):
    with open(name+'.csv') as f:return list(csv.DictReader(f))

def paired(cfg):
    rows=read('decisions')
    pairs=[]
    for m in test+apollo:
        groups,y,H,P,B=load(m)
        Q=channel(H,cfg['scale'])
        for j,ids in enumerate(groups):
            ds=[r for r in rows if int(r['region'])==m and int(r['group'])==j]
            assert len(ds)==107
            item=dict(region=m,group=j,station=y[j])
            for mode in ['eig','spread']:
                row=next(r for r in ds if r['mode']==mode and r['k']=='6')
                a=list(map(int,row['frames'].split()))
                assert len(set(a))==6 and a[:2]==[0,1]
                U,V=P[ids].copy(),B[ids].copy()
                U[np.setdiff1d(np.arange(len(ids)),a)]=np.nan
                V[np.setdiff1d(np.arange(len(ids)),a)]=np.nan
                p,b=run(U,V,Q,cfg['temp'],mode,stop=6)[6]
                assert a==b and np.isfinite(p).all()
                np.testing.assert_allclose(-np.log2(p[y[j]]),float(row['bits']))
                item[mode]=float(row['hit'])
                item[mode+'_gap']=np.diff(np.r_[sorted(a),len(ids)]).max()/len(ids)
                item[mode+'_loss']=float(row['bits'])
            pairs.append(item)
    save('paired',pairs)
    for region in (test,apollo):
        d=[r for r in pairs if r['region'] in region]
        delta=np.array([r['eig']-r['spread'] for r in d])
        print(region,'wins losses',sum(delta>0),sum(delta<0),'mean largest gap',
              np.mean([[r['eig_gap'],r['spread_gap']] for r in d],0))
        if region==apollo:
            rng=np.random.default_rng(36211)
            sums=np.zeros((20000,2))
            for m in region:
                x=[(a,b) for a,b in zip(d,delta) if a['region']==m]
                clusters=np.array([[sum(b for a,b in x if a['station']==s),
                     sum(a['station']==s for a,b in x)] for s in sorted(set(a['station'] for a,b in x))])
                sums+=clusters[rng.integers(len(clusters),size=(len(sums),len(clusters)))].sum(1)
            print('station cluster bootstrap',np.percentile(sums[:,0]/sums[:,1],[2.5,97.5]))

def control():
    out=[]
    for m in [2,4,6,8,10,11]+apollo:
        H=np.load(f'../observability/bank{m}.npz')['H'][:,0,:5].astype(float)
        Q=channel(H.reshape(len(H),5,72,10).mean(-1),2*np.sqrt(3)/np.pi)[:,:,::6].reshape(len(H),60,16)
        acc=np.zeros(3)
        for i in range(12):
            for z in range(16):
                w=Q[:,i,z]/(12*len(H))
                p=w/w.sum()
                g=gain(p,Q)
                g[i::12]=-np.inf
                a=g[:12].argmax()
                joint=g.argmax()
                random_move=np.arange(1,5)*12+a
                def hits(k):return (w[:,None]*Q[:,k]).max(0).sum()
                acc+=[hits(a),hits(joint),np.mean([hits(k) for k in random_move])]
        out.append(dict(region=m,rotate=acc[0],joint=acc[1],random_move_at_rotation_heading=acc[2]))
    save('control',out)
    for rows in [out[:6],out[6:]]:print('equal headings',np.mean([list(r.values())[1:] for r in rows],0))

if __name__=='__main__':
    verify()
    cfg=json.loads(Path('config.json').read_text())
    rerun=fit()
    for key in cfg:np.testing.assert_allclose(cfg[key],rerun[key])
    paired(cfg)
    control()
    for r in read('motion'):
        if r['case']=='matched':
            m=int(r['region'])
            first=next(t for t in read('motion') if t['region']==r['region'] and t['case']=='matched')
            assert abs(float(r['loss'])+float(r['predicted_bits'])-float(first['loss'])-float(first['predicted_bits']))<1e-8
    print('Verified frozen inputs, calibration, unseen-frame isolation and entropy identity.')
