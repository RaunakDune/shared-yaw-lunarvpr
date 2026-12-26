"""Exploratory check from the polar renderer RNG. Never imported by the planner."""
from audit import *
@lru_cache(None)
def headings(name,station):
    seed=657208 if name[0]=='f' else 190403
    rng=np.random.default_rng(seed+100*int(name[1:])+station)
    rng.normal(0,30,2);rng.uniform(size=2)
    rng.normal(size=(811,811))
    yaw=rng.uniform(0,360)
    advance=rng.choice([1,-1])*rng.uniform(17,30)
    a=[]
    for i in range(12):
        a.append([(yaw+i*advance+rng.normal(0,2))%360,rng.uniform(-22,6),rng.uniform(-18,18)])
        for n in [12,55,260]:rng.normal(size=(n,n))
        rng.uniform()
        rng.normal(0,3,(512,512))
        rng.uniform(size=3)
        rng.integers(40,205);rng.random()
    return np.array(a)
def rotation(pose):
    y,p,r=np.deg2rad(pose)
    c,s=np.cos,np.sin
    return np.array([[c(y),0,s(y)],[0,1,0],[-s(y),0,c(y)]])@np.array([[1,0,0],[0,c(p),s(p)],[0,-s(p),c(p)]])@np.array([[c(r),-s(r),0],[s(r),c(r),0],[0,0,1]])
def overlap(poses,earlier,last):
    t=np.tan(np.deg2rad(24.5))
    u=((np.arange(160)+.5)/80-1)*t
    x,y=np.meshgrid(u,u)
    rays=np.stack([x,y,np.ones_like(x)],2).reshape(-1,3)@rotation(poses[last]).T
    shared=np.zeros(len(rays),bool)
    for i in earlier:
        a,b,c=(rays@rotation(poses[i])).T
        shared|=np.maximum(abs(a),abs(b))<t*c
    return shared.mean()
def run():
    results={(r['block'],int(r['group'])):r for r in read('decisions.csv') if r['method']=='terrain'}
    rows=[]
    for block in old.test[6:]+fresh:
        for i,((x,q,v,t,e),yaw,sun) in enumerate(load(block)):
            r=results[block,i]
            seq=np.array(list(map(int,r['order'].split())))
            earlier=seq[:-1][v[seq[:-1]]]
            poses=headings(block,t)
            true=poses[:,0]
            gap=abs((true[earlier]-true[seq[-1]]+180)%360-180).min() if len(earlier) else 0.
            rows.append(dict(block=block,group=i,station=t,valid=int(v[seq[-1]] and len(earlier)>0),
                      earlier=len(earlier),estimate=float(r['gap']),actual=gap,
                      overlap=overlap(poses,earlier,seq[-1]),overlap_all=overlap(poses,seq[:-1],seq[-1]),
                      usable=int(v.sum()),max_valid=int(len(earlier)+v[seq[-1]])))
    save('heading_check',rows)
    for k in ['p','f']:
        a=[r for r in rows if r['block'][0]==k]
        b=[r for r in a if r['valid'] and r['earlier']>=2]
        print(k,'all 12 valid frames',sum(r['usable'] for r in a),'under 3',sum(r['usable']<3 for r in a),
            'two plus sixth',len(b),'actual gap',sum(r['actual']>=55 for r in b),'estimated gap',
            sum(r['estimate']>=55 for r in b),'both',sum(min(r['actual'],r['estimate'])>=55 for r in b))
if __name__=='__main__':run()
