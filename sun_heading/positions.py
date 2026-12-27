"""Added after the freeze: the camera position that the search without the Sun finds at the true station, against measured positions. No photograph is read.  python positions.py      writes positions.csv
Apollo 12 around the lunar module and the ALSEP: positions from photogrammetry (apollo12_cameras.csv, Pustynski 2021) and the scores archived in ../flat_sites. Traverse: positions from the planimetric maps (pans.json)."""
import csv,json
import numpy as np
from pathlib import Path
SUN=Path(__file__).resolve().parent;ROOT=SUN.parent;rows=lambda p:list(csv.DictReader(open(p)));R=1737400.
cam={r['frame']:(float(r['east']),float(r['north'])) for r in rows(SUN/'apollo12_cameras.csv')};site=json.loads((ROOT/'measured_focal/sites.json').read_text())['12'];lm=site['LM'];place={k:np.deg2rad([(v[1]-lm[1])*np.cos(np.deg2rad(lm[0])),v[0]-lm[0]])*R for k,v in site.items()};out=[]
P=json.loads((ROOT/'measured_focal/panoramas.json').read_text());F={int(r['panorama']):r for r in rows(ROOT/'flat_sites/apollo.csv') if r['set']=='new' and r['mission']=='12' and r['views']=='all' and r['method']=='position search'}
for i in range(5,12):
    t=np.mean([cam[f] for f in P[i]['frames'] if f in cam],0)-place[P[i]['station']];e=np.array([float(F[i]['east']),float(F[i]['north'])]);z=np.load(ROOT/'flat_sites/data/apollo_new.npz');k=np.flatnonzero((z['panorama']==i)&(z['mission']==12)&(z['views']=='all')&(z['method']=='search'))[0];s=z['score'][k];out.append(dict(panorama=P[i]['name'],source='photogrammetry',true_east=round(t[0],1),true_north=round(t[1],1),east=e[0],north=e[1],distance=round(float(np.hypot(*(e-t))),1),rank=int((s>s[z['station'][k]]).sum())+1))
A={int(r['panorama']):r for r in rows(SUN/'apollo.csv') if r['set']=='eva2' and r['part']=='region' and r['views']=='all' and r['method']=='position search, no Sun'}
for p in json.loads((SUN/'pans.json').read_text())['panoramas']:r=A[p['panorama']];e=np.array([float(r['east']),float(r['north'])]);out.append(dict(panorama=p['name'],source='planimetric map',true_east=0.,true_north=0.,east=e[0],north=e[1],distance=round(float(np.hypot(*e)),1),rank=int(r['rank'])))
with open(SUN/'positions.csv','w',newline='') as f:w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
for r in out:print(r)
for s in ('photogrammetry','planimetric map'):q=[r for r in out if r['source']==s];print(s,len(q),'within 20 m',sum(r['distance']<=20 for r in q),'and their ranks',[r['rank'] for r in q if r['distance']<=20],'others',[r['rank'] for r in q if r['distance']>20],'share of the searched disk within 20 m %.2f'%((20/60)**2))
