"""Post-freeze reconstruction of test errors and decisions from the saved arrays."""
from study_fit import *
from continuous_fit import angles,b
verify()
for tag in ['simulation','split','apollo']:
    a=np.load(tag+'.npz')
    results=json.load(open(tag+'.json'))
    d=np.genfromtxt(tag+'.csv',delimiter=',',names=True)
    if tag=='apollo':
        prev=np.genfromtxt('../geograph/apollo.csv',delimiter=',',names=True)
        for k in ['region','station','group','pivot']:assert np.array_equal(prev[k],d[k])
    pooled=[];sizes=[]
    for key,stats in results.items():
        data={k.split('_',1)[1]:a[k] for k in a if k.startswith(key+'_')}
        rows=d[d['region']==int(key)]
        for name in ['pivot','graph','single','full','least','fixed']:
            v=data[name]
            assert np.isfinite(v).all()
            best=v.max(1)
            assert np.array_equal(np.where((v==best[:,None]).sum(1)==1,v.argmax(1),-1),rows[name])
            assert np.allclose(normalize(v).max(1),rows[name+'_confidence'])
        raw=data['tracks']
        t,mask,node,cam=raw[:,:4].astype(int).T
        sel=mask==1
        assert not set(t[sel])&set(t[~sel])
        assert np.array_equal(np.unique(t[sel]),data['test_ids'])
        assert len(data['points'])==len(data['train_ids']) and np.isfinite(data['points']).all()
        assert np.isfinite(data['centers']).all()
        cams,c=np.unique(raw[:,2:4].astype(int),axis=0,return_inverse=True)
        assert np.array_equal(cams,data['cameras'])
        ids=np.unique(t[sel],return_inverse=True)[1].ravel()
        err=angles(data['obs'][sel],ids,node[sel],c.ravel()[sel],data['translation'],data['rotation'])
        assert np.allclose(err,data['test_final'])
        z=np.stack([data['test_'+k] for k in ['fixed','least','full','final']],1)
        count=np.bincount(ids)
        multi=np.array([len(np.unique(node[t==j])) for j in data['train_ids']])
        sizes.append([*stats['size'].values(),stats['final']['rejected'],sum(multi>=3)])
        pooled.append(np.c_[z,count])
        print(tag,key,'train/test, median errors (fixed least robust final), multi test',len(multi),len(z),
              np.round(np.median(z,0),4),sum(count>=3))
    print('totals train,test,multi test,conflicts,train obs,edges,rejected,3+ panoramas',np.sum(sizes,0))
    a0=np.concatenate(pooled)
    for part in [a0,a0[a0[:,-1]>=3]]:
        if len(part):print('n, medians, robust improves, final improves',len(part),np.median(part[:,:4],0),
                         sum(part[:,2]<part[:,0]),sum(part[:,3]<part[:,0]))
    if tag!='apollo':
        for field in ['position','ray']:
            print(field,[np.median([r[k][field] for r in results.values()]) for k in ['fixed','least','full','final']])
    for k in ['graph','single','fixed','least']:
        print('changed vs',k,sum(d[k]!=d['full']))
    for row in d[d['graph']!=d['full']]:
        print('region,group,truth,graph,fixed,least,full',[int(row[k]) for k in ['region','group','station','graph','fixed','least','full']])

# Post hoc breakdown by number of labeled sites and observation count.
a=np.load('apollo.npz')
groups=[]
for m in [15,16,17]:
    get=lambda k:a[str(m)+'_'+k]
    raw=get('tracks')
    s=d[d['region']==m]['station'].astype(int)
    t,mask,node,cam=raw[:,:4].astype(int).T
    test=mask==1
    c=np.unique(raw[:,2:4].astype(int),axis=0,return_inverse=True)[1].ravel()
    tids=np.unique(t[test],return_inverse=True)[1].ravel()
    noadjust=angles(get('obs')[test],tids,node[test],c[test],get('translation')*0,get('rotation')*0)
    nsites=np.array([len(set(s[node[t==l]])) for l in get('test_ids')])
    block=np.c_[np.full(len(nsites),m),np.bincount(tids),nsites,get('test_fixed'),get('test_full'),noadjust,get('test_final')]
    groups.append(block)
allrows=np.concatenate(groups)
for m in [15,16,17,0]:
    a0=allrows[allrows[:,0]==m] if m else allrows
    for key,b0 in [('all',a0),('3+ rays',a0[a0[:,1]>=3]),('3+ sites',a0[a0[:,2]>=3]),('3+ rays multiple sites',a0[(a0[:,1]>=3)&(a0[:,2]>1)])]:
        if len(b0):print(m,key,len(b0),'before adjusted final-frozen final-adjusted',np.median(b0[:,3:],axis=0).round(4),
                         'paired change',round(np.median(b0[:,6]-b0[:,5]),5),'wins',sum(b0[:,6]<b0[:,5]))
np.savetxt('bearing_errors.csv',allrows,delimiter=',',fmt='%.10g',comments='',header='region,observations,stations,graph_fixed,graph_adjusted,final_fixed,final_adjusted')
p=Path('bearing_errors.csv')
p.write_bytes(p.read_text().encode())
