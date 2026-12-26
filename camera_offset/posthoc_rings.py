"""Post hoc ring closure when every film frame has the scale of its own crosses (posthoc_focal.py). NumPy and SciPy. python posthoc_rings.py"""
from rings import *
from scipy.stats import wilcoxon
old={(int(r['mission']),int(r['panorama'])):r for r in csv.DictReader(open(HERE/'rings.csv'))};out=[]
for m in (11,12,14,15,16,17):
    d=np.load(DATA/f'frame_scale{m}.npz')
    for i,n in enumerate(d['lengths']):
        n=int(n);A,B=steps(d[f'L{i}'],n),steps(d[f'N{i}'],n);w=path(A,B,n) if n>=8 else None
        if w:o=old.get((m,i));out.append(dict(mission=m,panorama=i,rotation=round(close(A,w)[0],2),offset=round(close(B,w)[0],2),rotation_frozen=o and float(o['cal_rotation']),offset_frozen=o and float(o['cal_offset']),offset_per_height=round(float(d[f'g{i}'][0]),3)))
with open(HERE/'posthoc_rings.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
for lab,ms in (('Apollo 11, 12, 14',(11,12,14)),('Apollo 15 to 17',(15,16,17))):
    y=[r for r in out if r['mission'] in ms];a=np.array([abs(r['rotation'])-abs(r['offset']) for r in y]);print(lab,len(y),'turns | rotation only',describe([r['rotation'] for r in y]),'| with offset',describe([r['offset'] for r in y]),'| offset closer in',int((a>0).sum()),'p %.4f'%wilcoxon(a).pvalue)
for r in out:
    if r['mission']<15:print(r)
