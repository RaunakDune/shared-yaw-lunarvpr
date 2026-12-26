"""Focal length of every processed frame from the scanner scale and the crop. No map, station or skyline is read.  python calibrate.py PROCESSING.jsonl...
Every scan is 1,100 pixels wide and holds the full strip of 70 mm film. The crosses 10 mm apart give the scanner scale in pixels per mm, one median per mission.
A frame cropped to a square of side s (less an inset on each edge) and resized to 512 pixels then has focal length LENS * scale * 512 / (s - 2 inset)."""
import json,sys,csv
import numpy as np
from pathlib import Path
HERE=Path(__file__).resolve().parent;LENS=61.1;RECT=512*LENS/54;OFF=Path(sys.argv[1]);LOG=sys.argv[2:]
R={}
for p in LOG:
    for l in open(p):
        r=json.loads(l)
        if 'side' in r:R[r['frame']]=r
crop=lambda f:R[f]['side']-2*R[f]['inset_px']
out={};rows=[];scale={}
for m in (11,12,14,15,16,17):
    d=np.load(OFF/f'film{m}.npz');fr=d['frames'].astype(str);rect=d['rectified'];c=np.array([crop(f) for f in fr],float);ok=(d['strength']>=60)&~rect&np.array([R[f]['method']=='terrain' for f in fr])
    v=d['pitch'][ok]*c[ok]/5120;s=float(np.median(v));scale[m]=s;f=np.where(rect,RECT,LENS*s*512/c);out.update({f'frame{m}':fr,f'old{m}':d['f0'],f'magazine{m}':d['f'],f'scan{m}':f,f'rectified{m}':rect})
    n=~rect;rows.append(dict(mission=m,frames=int(n.sum()),frames_for_scale=int(ok.sum()),pixels_per_mm=round(s,3),scale_low=round(float(np.percentile(v,5)),3),scale_high=round(float(np.percentile(v,95)),3),focal_median=round(float(np.median(f[n])),1),focal_low=round(float(np.percentile(f[n],5)),1),focal_high=round(float(np.percentile(f[n],95)),1),wrongly_cropped=int((abs(f[n]/np.median(f[n])-1)>.08).sum()),before=round(float(np.median(d['f0'][n])),1)))
np.savez_compressed(HERE/'focal.npz',scale_missions=list(scale),scale=list(scale.values()),**out)
with open(HERE/'focal.csv','w',newline='') as h:w=csv.DictWriter(h,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for r in rows:print(r)
