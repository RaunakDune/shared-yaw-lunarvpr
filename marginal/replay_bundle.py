"""Implementation cross-check with historical unmasked inputs. No fitting."""
from chain import *
import bundle_mask as bm
verify()
old=np.load('../continuous/apollo.npz')
for m in (15,16,17):
    with chdir('../adjustment'):data=opt.load(m)
    groups,edge,f,*_=data
    stored=np.load(f'../pivot_ba/tracks{m}.npz')
    a={k:stored[k] for k in stored.files if k.startswith('arr_')}
    a['match']=np.load('../multibase/overlap.npz')[str(m)]
    a['A']=np.load(f'../adjustment/proposals{m}.npz')['values']
    # Supply the archived inputs through the same masked driver.
    load=np.load
    try:
        np.load=lambda path,*args,**kwargs:a if str(path)==f'input_bundle{m}.npz' else load(path,*args,**kwargs)
        z,_=bm.bundle(m,dict(edge=edge,f=f),groups,p.labels(m,groups))
    finally:np.load=load
    for k in z:
        ref=old[str(m)+'_'+('full' if k=='bundle' else k)]
        np.testing.assert_allclose(z[k],ref,atol=1e-7)
    print('reproduced original logits',m,flush=True)
