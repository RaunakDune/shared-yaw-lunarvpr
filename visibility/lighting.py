"""Exploratory paired east versus west illumination. No new fitting."""
import contextlib
from audit import *
def run():
    c=json.load(open('config.json'));g=c['mix']['gain']
    rows=[]
    for m in [8,9,10,11]:
        block=f'p{m}'
        assert Path(f'sites{m}.csv').read_bytes()==Path(f'reverse/sites{m}.csv').read_bytes()
        aa,bb=[np.load(f'{prefix}feature{m}.npz')['sun'] for prefix in ['','reverse/']]
        np.testing.assert_allclose(aa[:,0]+bb[:,0],360)
        np.testing.assert_allclose(aa[:,1],bb[:,1])
        for folder in ['.','reverse']:
            with contextlib.chdir(folder):
                sha={n:h for h,n in (r.split('  ') for r in Path('archive.sha256').read_text().splitlines())}
                for f in [f'sites{m}.csv',f'feature{m}.npz',f'quality_{block}.npz']:
                    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==sha[f]
                assert sha[f'query{m}.npz']==np.load(f'quality_{block}.npz')['sha']
                az=np.load(f'feature{m}.npz')['sun']
                for i,r in enumerate(data(block)):
                    path=replay(r,c,'mix','active',g)
                    j=choose(path,g,c['threshold'])
                    last=path[-1][-1]
                    rows.append(dict(block=block,group=i,station=r[3],condition='original' if folder=='.' else 'paired',
                         direction='east' if az[12*i,0]<180 else 'west',elevation=round(r[4],2),
                         usable=r[2].sum(),correct=int((last>=last[r[3]]).sum()==1),
                         issue=int(j>=0),error=int(j>=0 and path[j][-1].argmax()!=r[3])))
    save('paired_sun',rows)
    for d in ['east','west']:
        for b in ['all','p8','p9','p10','p11']:
            a=[r for r in rows if r['direction']==d and b in ['all',r['block']]]
            print(d,b,'usable, hits, issued, errors',*[sum(r[k] for r in a) for k in ['usable','correct','issue','error']])
if __name__=='__main__':run()
