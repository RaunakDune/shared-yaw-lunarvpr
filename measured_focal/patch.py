"""Edit the copied extraction scripts: read the focal length from one table, skip the hash locks of the originals, and add an unmasked variant."""
from pathlib import Path
import re
tag=Path('focal_tag').read_text().strip();new=tag=='new'
def edit(p,*pairs):
    s=Path(p).read_text(encoding='utf-8-sig')
    for a,b in pairs:assert s.count(a)>=1,(p,a);s=s.replace(a,b)
    Path(p).write_text(s)
hook='''_data=data
def data(m):
    im,f,T=_data(m)
    if m>=15:
        t=np.load('../../measured_focal/focal.npz');assert np.allclose(t[f'old{m}'],f);f=t[f'%s{m}'].astype(float)
    return im,f,T

def process(m):'''%('scan' if new else 'old')
edit('dense/measure.py',('def process(m):',hook),('        from evaluate import verify\n        verify()\n','        pass\n'))
edit('dense/ms_collect.py',('            from ms_eval import verify\n            verify()\n','            pass\n'))
s=Path('marginal/measure_pose.py').read_text(encoding='utf-8-sig')
a="    np.testing.assert_allclose(P[:,:,0],ref['pose'][k],atol=.001)\n";b="    np.testing.assert_allclose(B[:,:,0,0],ref['feature'][k,:,:,0,0],atol=1e-5)\n";assert s.count(a)==s.count(b)==1
s=s.replace(a,'' if new else "    print('largest pose difference from the archive',float(abs(P[:,:,0]-ref['pose'][k]).max()),flush=True)\n").replace(b,'' if new else "    print('largest boundary difference from the archive',float(abs(B[:,:,0,0]-ref['feature'][k,:,:,0,0]).max()),flush=True)\n").replace('Pool(6)','Pool(24)')
Path('marginal/measure_pose.py').write_text(s)
r=s.replace("out=Path('../marginal')","out=Path('../marginal_raw')").replace("c.kinds=['grid']*n","c.kinds=['raw']*n").replace("k=m//2 if m<8 else 0","k=m//2 if m<8 else 1").replace("mask=c.mask_grid(c.grids[i],'grid')\n    image=cv2.inpaint(c.images[i],mask,3,cv2.INPAINT_NS)","mask=np.zeros((512,512),'uint8')\n    image=c.images[i]")
assert r.count("'raw'")==1 and 'marginal_raw' in r and 'image=c.images[i]' in r and 'else 1' in r
Path('marginal_raw/measure_pose.py').write_text(r);print('patched',tag)
