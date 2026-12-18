from research import *
if lock.exists():verify()
node=np.array([0,0,1,2])
pair=np.array([[0,1,2],[2,2,3]])
p=np.array([.9,.8,.7])
t=cluster(node,pair,p,.6)
assert t[0]==t[2]==t[3] and t[1]!=t[2]
assert len(np.unique(cluster(node,pair,p,.95)))==4
assert np.array_equal(counts(t,np.array([4,2,4,4])),[3,3,3])
x=np.zeros((4,12))
x[:,0]=[0,0,2,-3]
x[:,3:6]=b.unit([0,0,100]-x[:,:3])
x[1,3:6]=[0,1,0]
x[:,6:11]=100
x[:,11]=1
h=json.load(open('config.json'))['params']
q=probabilities(x,node,pair,np.zeros(3,bool),h)
assert np.all((q>=0)&(q<=1)) and q[0]>q[1] and q[0]>h[2]
assert 2 in proposals(x,node)
data=inputs(0,False)
s,ids,edges,z,o=data
r=runmodel(data,h,'joint')
assert not np.any(~s.train[ids])
assert np.isfinite(r['delta']).all()
assert np.all(s.t[ids[edges[0]]]==s.t[ids[edges[1]]])
s.t[:]=-1
s.Z[:]=0
s.y[:]=0
r2=runmodel(data,h,'joint')
for k in r:np.testing.assert_array_equal(r[k],r2[k])
print('Discovery checks passed')
