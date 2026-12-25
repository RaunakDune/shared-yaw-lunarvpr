"""Post-freeze reflection and per-panorama comparisons for the axial arm."""
from audit import *
def diagnostic():
    cfg=json.load(open('config.json'))
    rows=[]
    for m in test+missions:
        d,g,y,sky,sun=load(m)
        z=cfg['sky']*sky
        for tag,w in [('common',cfg['full']['positive']),('own',cfg['axial']['fused'])]:
            for name,x in [('axial',d['axial']),('flip',np.load(f'flip{m}.npz')['axial'])]:
                inc=evidence((dict(axial=x),g,y,sky,sun),'axial',w)
                P=logp(z+inc)
                for j,t in enumerate(y):
                    rows.append(dict(region=m,group=j,truth=t,arm=name,scale=tag,pred=P[j].argmax(),hit=int(P[j].argmax()==t),
                         bits=-P[j,t]/np.log(2),margin=np.sort(z[j])[-1]-np.sort(z[j])[-2],sky=z[j].argmax()))
    save('reflection',rows)
    for ms in [test,missions]:
        for tag in ['common','own']:
            a,b=[[r for r in rows if r['region'] in ms and r['scale']==tag and r['arm']==arm] for arm in ['axial','flip']]
            for arm in [a,b]:
                print(ms,tag,arm[0]['arm'],sum(r['hit'] for r in arm),np.mean([r['bits'] for r in arm]),
                    [(r['region'],r['group'],r['hit']) for r in arm if r['pred']!=r['sky']])
    old=[r for r in read('../semantic/apollo') if r['condition']=='grid']
    print('older clipped ties',sum(r['sky']=='-1' for r in old))
    for k in ['full','balanced','mirror_common','axial','axial_common','bundle_full','bundle_mirror']:
        def arm(name):return [r for r in read('predictions') if r['method']==name and int(r['region']) in missions]
        print(k,[(r['region'],r['group'],r['hit']) for r,v in zip(arm(k),arm('bundle' if k.startswith('bundle') else 'sky')) if r['pred']!=v['pred']])
if __name__=='__main__':diagnostic()
