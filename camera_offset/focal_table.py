"""Cross spacing and focal length of each film magazine, from data/film*.npz. NumPy only. python focal_table.py"""
import numpy as np,csv
from pathlib import Path
HERE=Path(__file__).resolve().parent;out=[]
for m in (11,12,14,15,16,17):
    d=np.load(HERE/f'data/film{m}.npz');mag=np.array([str(x).split('-')[1] for x in d['frames']]);rect=d['rectified'];good=(d['strength']>=22)&~rect
    for a in np.unique(mag[~rect]):
        z=(mag==a)&~rect;w=good&z;q=w if w.sum()>=5 else good
        lo,mid,hi=np.percentile(d['pitch'][q],[25,50,75]);out.append(dict(mission=m,magazine=a,frames=int(z.sum()),clear_frames=int(w.sum()),spacing_px=round(mid,2),quartile_low=round(lo,2),quartile_high=round(hi,2),focal_px=round(float(np.median(d['f'][z])),1),focal_before=round(float(np.median(d['f0'][z])),1)))
with open(HERE/'focal.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
n=np.array([r['frames'] for r in out]);f=np.array([r['focal_px'] for r in out]);k=np.array([r['mission']>14 for r in out])
print(len(out),'magazines',n.sum(),'frames, frame-weighted focal length %.1f, range %.1f to %.1f'%((n*f).sum()/n.sum(),f.min(),f.max()));print('Apollo 15 to 17:',n[k].sum(),'frames, %.1f'%((n*f)[k].sum()/n[k].sum()))
