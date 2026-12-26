"""Reproduce coefficients, links, path restrictions and decision-stage counts."""
from evaluate import *
import csv
def read(f):
    with open(f+'.csv') as stream:return list(csv.DictReader(stream))
def stats(names):
    c=json.load(open('config.json'))
    linkstats=[];sweeps=[]
    old_order={(r['block'],int(r['group'])):r['order'] for r in read('../confirm/decisions') if r['method']=='terrain'}
    for name in names:
        for r in cases(name):
            g=r['i'];ids,z,best,other=direct(r)
            if name in pl.regions:
                assert old_order[name,g]==' '.join(map(str,direct(r,'all')[0]))
            # No witness, unselected image, map pose at those images, or measured edge
            # can affect which frame is requested.
            blank=r.copy()
            unseen=np.setdiff1d(np.arange(len(r['v'])),ids[:-1])
            for k in ['x','q','v','yaw','pose']:
                blank[k]=r[k].copy()
                blank[k][unseen]=0
            blank['links']=np.empty((0,13))
            second=direct(blank)
            assert second[0]==ids and second[2:]==(best,other)
            np.testing.assert_array_equal(second[1],z)
            rel=graph(r['links'],ids,True)
            assert max(rel)<=ids[-1]
            assert set(graph(r['links'],ids,False))<=set(ids)
            ref=synthetic(name,g%12) if name not in sets['Apollo'] else None
            for l in r['links']:
                a,b=map(int,l[:2]);R=l[4:].reshape(3,3)
                np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-6)
                assert abs(np.linalg.det(R)-1)<1e-6
                err=angle(R.T@ref[a].T@ref[b]) if ref is not None else ''
                linkstats.append(dict(block=name,group=g,a=a,b=b,inliers=int(l[2]),residual=l[3],
                                  accepted=int(l[2]>=5 and l[3]<=.004),error=err))
            out=inspect_case(r,c,'pair','bridge')
            m=ids[-1]
            good=(out['ready'] and out['decision']==best and out['evidence']>0 and out['confidence']>=c['threshold'])
            fit=inspect_case(r,c,'pair','none')
            yes=lambda r:int(r['eligible'] and r['confidence']>=c['threshold'])
            before=ids[:-1]
            full=int(all(i in rel for i in before if r['v'][i]) and any(r['v'][i] for i in before))
            assert full==out['complete']
            errors=[angle(R.T@ref[i].T@ref[m]) for i,R in rel.items() if i in before and r['v'][i]] if ref is not None else []
            sweeps.append(dict(block=name,group=g,frames=len(r['v']),top_two=int(r['t'] in [best,other] and z[best]>z[other]),
                   ready=out['ready'],any_link=int(out['links']>0),complete=full,ready_full=int(out['ready'] and full),
                   ready_sep=int(out['ready'] and full and out['gap']>=55),odds=int(good),
                   issued=yes(out),no_motion=yes(fit),error_max=max(errors,default='')))
    return linkstats,sweeps
def run():
    check()
    c=json.load(open('config.json'))
    f=fit()
    np.testing.assert_allclose(f['weights'],c['weights'],atol=1e-8)
    assert f['threshold']==c['threshold'] and f['grid']==c['grid']
    links,stages=stats(old.train+old.cal+pl.regions)
    save('links',links);save('stages',stages)
    for key,ms in dict(train=old.train,cal=old.cal,**sets).items():
        a=[r for r in stages if r['block'] in ms]
        L=[r for r in links if r['block'] in ms and r['accepted']]
        print(key,len(a),'reliable edges',len(L),'median/p90/error>5',
           (np.percentile([r['error'] for r in L],[50,90]),sum(r['error']>5 for r in L)) if L and key!='Apollo' else '-')
        print({k:sum(r[k] for r in a) for k in ['top_two','ready','any_link','complete','ready_full','ready_sep','odds','issued','no_motion']})
if __name__=='__main__':run()
