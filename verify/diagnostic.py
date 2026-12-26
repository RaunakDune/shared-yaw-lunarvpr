"""Post-test evidence sensitivity and error ledger. No refit."""
from audit import *
def run():
    for line in Path('generation.sha256').read_text().splitlines():
        digest,f=line.split('  ')
        path=Path('../spectral/sweep_links.py' if f=='../dense/sweep_links.py' else f)
        raw=path.read_bytes()
        if path.name in ['measure_rotation.py','source_relight.py']:
            raw=raw.rstrip()+b'\r\n'
        assert hashlib.sha256(raw).hexdigest()==digest,f
    rows=read('predictions')
    sensitivity=[];fixes=[]
    for area,ms in sets.items():
        for mode in ['bridge','none','imu1']:
            if area=='Apollo' and mode=='imu1':continue
            a=[x for x in rows if x['block'] in ms and x['scheme']=='pair' and x['mode']==mode and int(x['issued'])]
            for t in [1,1.5,2,3,5,10]:
                keep=[x for x in a if float(x['evidence'])>=np.log(t)]
                sensitivity.append(dict(area=area,mode=mode,min_multiplier=t,issued=len(keep),errors=sum(1-int(x['right']) for x in keep)))
            if area=='Apollo' and mode=='bridge':
                for r in a:
                    m=int(r['block'][1:])
                    lab=np.load('../TerrainPose/labels.npz' if m==15 else f'../apollo{m}/validation.npz')
                    groups=np.unique(lab['pan'])
                    y=np.load(f'../inverse/prior{m}.npz')['y']
                    names={int(j):str(lab['station'][lab['pan']==p][0]) for p,j in zip(groups,y)}
                    fixes.append(dict(mission=m,group=r['group'],actual=names[int(r['truth'])],proposed=names[int(r['first'])],
                         rival=names[int(r['second'])],before=r['initial'],odds_factor=np.exp(float(r['evidence'])),
                         after=r['confidence'],separation=r['gap'],correct=r['right']))
    save('sensitivity',sensitivity);save('apollo_fixes',fixes)
if __name__=='__main__':run()
