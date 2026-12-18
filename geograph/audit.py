"""Post-freeze checks and edge influence. No fitting."""
from evaluate_graph import *
verify()
cfg=json.loads(Path('config.json').read_text())
def read(f):return np.genfromtxt(f+'.csv',delimiter=',',names=True)

def replay(tag):
    d=read(tag)
    archive=np.load(tag+'.npz')
    if tag=='apollo':
        baseline=read('../metric/apollo')
        for k in ['group','station','region','pivot','zero']:assert np.array_equal(d[k],baseline[k])
    print(tag,'isolated',sum(d['degree']==0),'changes vs pivot',sum(d['pivot']!=d['full']))
    for m in np.unique(d['region']).astype(int):
        a=d[d['region']==m]
        U=archive[f'unary{m}']
        E=dict(zip(map(tuple,archive[f'edges{m}']),archive[f'potential{m}']))
        for key in methods:
            z=archive[f'{key}{m}']
            assert np.isfinite(z).all()
            assert np.allclose(normalize(z).max(1),a[key+'_confidence'])
            assert np.array_equal(np.where((z==z.max(1,keepdims=True)).sum(1)==1,z.argmax(1),-1),a[key])
        assert np.allclose(marginal(U),archive[f'pivot{m}'])
        Z,it,res=beliefs(U,E,cfg['weight'])
        assert np.allclose(Z,archive[f'belief{m}'])
        assert np.allclose(marginal(Z),archive[f'full{m}'])
        assert np.allclose(Z[a['degree']==0],U[a['degree']==0])
        print(m,'edges',len(E),'iterations',it,'residual',res)
        if tag!='apollo':continue
        y=a['station'].astype(int)
        base=a['pivot']
        full=a['full']
        print('same-station links',sum(y[i]==y[j] for i,j in E),'of',len(E))
        def drop(pairs):
            Z,_,res=beliefs(U,{k:v for k,v in E.items() if k not in pairs},cfg['weight'])
            return marginal(Z).argmax(1),res
        choices=[];maximum=0
        for edge in E:
            pred,err=drop({edge})
            choices.append(pred);maximum=max(maximum,err)
            for idx in np.flatnonzero(pred!=full):
                changes.append([m,*edge,idx,y[idx],int(full[idx]),int(pred[idx])])
        choices=np.array(choices)
        print('deletions affecting any decision',sum((choices!=full).any(1)),'max residual',maximum)
        for j in np.flatnonzero((full!=base)|(full!=y)):
            neighbors=[i if j==k else k for i,k in E if j in (i,k)]
            pred,_=drop({k for k in E if j in k})
            assert pred[j]==base[j]
            print('group truth pivot full confidence-before/after degree same-site-neighbors flips',
                  j,y[j],int(base[j]),int(full[j]),round(a['pivot_confidence'][j],4),
                  round(a['full_confidence'][j],4),len(neighbors),sum(y[i]==y[j] for i in neighbors),
                  sum(choices[:,j]!=full[j]))
        # Descriptive oracle edge split, for attribution only.
        for same in [True,False]:
            pred,_=drop({(i,j) for i,j in E if (y[i]==y[j])!=same})
            print('keeping same-site' if same else 'keeping different-site',sum(pred==y))
        for key in ['single','infinite','average']:
            print('different decisions from full',key,sum(a[key]!=full))
changes=[]
for tag in ['simulation','split','apollo']:replay(tag)
with open('edge_changes.csv','w',newline='') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['region','removed_i','removed_j','group','station','full','after_removal'])
    w.writerows(changes)
