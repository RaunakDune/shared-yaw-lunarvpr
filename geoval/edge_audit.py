"""Exploratory edge-distance controls using the original archived factors."""
from validation_geo import np, csv, distance, axes, normalize, marginal, beliefs, json, verify
verify()
ref=np.load('../geograph/apollo.npz')
weight=json.load(open('config.json'))['weight']
rows=[r for r in csv.DictReader(open('decisions.csv')) if r['kind']=='original']
out=[]
for m in [15,16,17]:
    q=[r for r in rows if int(r['region'])==m]
    U=ref[f'unary{m}']
    E=dict(zip(map(tuple,ref[f'edges{m}']),ref[f'potential{m}']))
    y=np.array([int(r['station']) for r in q if r['case']=='pivot'])
    D=distance(axes(m)[:,1],axes(m)[:,1])[y][:,y]
    def predict(edges):
        return normalize(marginal(beliefs(U,edges,weight)[0]))
    for r in q:
        keep=set(map(int,r['keep'].split('.')))
        a=predict({k:v for k,v in E.items() if set(k)<=keep})[int(r['group'])]
        assert a.argmax()==int(r['choice'])
        np.testing.assert_allclose(a.max(),float(r['confidence']),atol=1e-7)
    pivot=marginal(U).argmax(1)
    full=predict(E).argmax(1)
    for name,mask in [('all',D>=0),('same',D==0),('near',D<=1000),
                      ('near_distinct',(D>0)&(D<=1000)),('far',D>1000)]:
        edges={k:v for k,v in E.items() if mask[k]}
        p=predict(edges)
        z=p.argmax(1)
        out.append(dict(region=m,case=name,edges=len(edges),correct=sum(y==z),
                        differ_pivot=sum(z!=pivot),differ_full=sum(z!=full),
                        total_loss=-np.log(p[np.arange(len(y)),y]).sum()))
with open('edge_audit.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=out[0],lineterminator='\n')
    w.writeheader();w.writerows(out)
