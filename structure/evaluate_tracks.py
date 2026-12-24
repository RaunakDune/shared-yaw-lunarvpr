from relief import *
def verify():
    for line in Path('freeze.sha256').read_text().splitlines():
        h,name=line.split('  ')
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==h,name
def evaluate():
    verify()
    cfg=json.load(open('config.json'))
    w=np.array(cfg['model'])
    old=np.load('../marginal/apollo.npz')
    records=[];points=[];rows=[];holdout=[];scores={};landmarks={}
    for m in test+real:
        U,A,y,meta,pts=raw(m,w)
        records.extend(meta);points.extend(pts)
        d=np.load(f'cloud{m}.npz')
        for j in range(len(y)):
            x=d[f'x{j}']
            landmarks[f'm{m}_{j}']=x
            for i in np.where((x[:,8]>=3)&(x[:,11]>0))[0]:
                holdout.append(dict(region=m,group=j,track=i,views=int(x[i,8]),error=x[i,9],rotation=x[i,10]))
        z={k:logits(U,A,k,cfg['weight']) for k in arms}
        np.testing.assert_allclose(z['flat'],z['pivot'],atol=1e-9)
        if m in real:
            assert np.array_equal(y,old[f'{m}_truth'])
            a=old[f'{m}_pivot']
            np.testing.assert_allclose(z['pivot']-z['pivot'][:,:1],a-a[:,:1],atol=1e-6)
            z['bundle']=old[f'{m}_bundle']
            for k in ['full','reverse']:z['bundle_'+k]=z['bundle']+(z[k]-z['pivot'])
        for k,a in z.items():
            scores[f'{m}_{k}']=a
            pred,bits,confidence,brier=metrics(a,y)
            for j,s in enumerate(y):
                rows.append(dict(region=m,group=j,method=k,truth=s,pred=pred[j],hit=int(pred[j]==s),
                   bits=bits[j],confidence=confidence[j],brier=brier[j]))
        print(m,flush=True)
    np.savez_compressed('landmarks.npz',**landmarks)
    np.savez_compressed('scores.npz',**scores)
    save('support',records);save('depth',points);save('last_view',holdout);save('predictions',rows)
    summary=[]
    for k in z:
        for ms in [test,[15],[16],[17],real]:
            a=[r for r in rows if r['method']==k and r['region'] in ms]
            if a:summary.append(dict(method=k,regions='-'.join(map(str,ms)),hits=sum(r['hit'] for r in a),
                **{t:np.mean([r[t] for r in a]) for t in ['bits','confidence','brier']}))
    save('summary',summary)
if __name__=='__main__':
    verify()
    if sys.argv[1:]==['build']:
        for m in test+real:build(m)
    evaluate()
