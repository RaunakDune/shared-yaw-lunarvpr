"""Places that Curiosity came back to.   python pairs.py      writes waypoints.json, pairs.json and frames.json
Waypoints: the public traverse map of the mission. A return: the rover stops within 25 m of a waypoint that is at least 10 sols older and was at least 25 m away from it in between. Of all returns to one neighborhood (60 m) the one with the most sols in between is kept.
Panorama of a waypoint: full frames of the left navigation camera taken there, one for every 20 degrees of azimuth, at least six over at least 200 degrees. Candidates: the old waypoint and the ten nearest others that are at least 100 m away from the new one and from each other and older than the return.
Pointing: camera vector and attitude of the raw image list. Written before any picture was looked at."""
import json,time,urllib.request
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
def get(u,n=4):
    for k in range(n):
        try:return json.load(urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=60))
        except Exception as e:
            if k==n-1:raise
            time.sleep(3)
W=H/'waypoints.json'
if not W.exists():W.write_text(json.dumps([f['properties'] for f in get('https://mars.nasa.gov/mmgis-maps/MSL/Layers/json/MSL_waypoints.json')['features']]))
P=json.loads(W.read_text());E=np.array([[p['easting'],p['northing']] for p in P],float);sol=np.array([p['sol'] for p in P],int);C=H/'cache';C.mkdir(exist_ok=True)
def turn(q,v):w,x,y,z=q;R=np.array([[1-2*(y*y+z*z),2*(x*y-w*z),2*(x*z+w*y)],[2*(x*y+w*z),1-2*(x*x+z*z),2*(y*z-w*x)],[2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)]]);return R@v
vec=lambda s:np.array([float(a) for a in s.strip('()').split(',')])
def sols(s):
    f=C/f'{s}.json'
    if not f.exists():
        o=[]
        for cam in ('NAV_LEFT_A','NAV_LEFT_B'):
            k=0
            while True:
                d=get(f'https://mars.nasa.gov/api/v1/raw_image_items/?order=sol+asc&per_page=100&page={k}&condition_1=msl:mission&condition_2={cam}:instrument&condition_3={s}:sol:gte&condition_4={s}:sol:lte&extended=');o+=[{a:i[a] for a in ('imageid','subframe_rect','scale_factor','site','drive','camera_vector','attitude','https_url','url','date_taken')} for i in d['items']];k+=1
                if not d.get('more'):break
        f.write_text(json.dumps(o));time.sleep(.3)
    return json.loads(f.read_text())
def pan(i):
    p=P[i];nxt=int(sol[i+1]) if i+1<len(P) else int(sol[i])+3;o=[]
    for s in range(int(sol[i]),min(nxt,int(sol[i])+4)+1):
        for x in sols(s):
            if x['subframe_rect']=='(1,1,1024,1024)' and x['scale_factor']==1 and x['site']==p['site'] and x['drive']==p['drive'] and x['camera_vector'] and x['attitude'] and 'UNK' not in x['camera_vector']+x['attitude']:v=turn(vec(x['attitude']),vec(x['camera_vector']));o.append((x['imageid'],x.get('https_url') or x['url'],float(np.rad2deg(np.arctan2(v[1],v[0]))%360),float(np.rad2deg(np.arcsin(-v[2]/np.linalg.norm(v)))),x['date_taken']))
    o=[x for x in o if -30<x[3]<10];k=[]
    for x in sorted(o,key=lambda x:abs(x[3]+8)):
        if all(abs((x[2]-y[2]+180)%360-180)>=20 for y in k):k.append(x)
    k.sort(key=lambda x:x[2])
    if len(k)<6:return None
    a=np.array([x[2] for x in k]);return k if 360-np.diff(np.r_[a,a[0]+360]).max()>=200 else None
if __name__=='__main__':
    D=np.hypot(*(E[:,None]-E[None]).transpose(2,0,1));R=[]
    for i in range(len(P)):
        for j in range(i+1,len(P)):
            if D[i,j]<=25 and sol[j]-sol[i]>=10 and D[i][i:j].max()>=25:R.append((int(sol[j]-sol[i]),i,j))
    R.sort(reverse=True);out=[];F={};print(len(R),'returns')
    from concurrent.futures import ThreadPoolExecutor
    Z=set();seen=[]
    for d,i,j in R:
        if any(np.hypot(*(E[j]-E[q]))<30 for q in seen):continue
        seen.append(j);near=[int(k) for k in np.argsort(D[j]) if D[j,k]>=100 and sol[k]<sol[j]][:45];Z|={i,j,*near[::3]}
    want=sorted({s for q in Z for s in range(int(sol[q]),min(int(sol[q+1]) if q+1<len(P) else int(sol[q])+3,int(sol[q])+4)+1)});print(len(seen),'neighborhoods',len(want),'sols to look up',flush=True)
    def quiet(s):
        try:sols(s)
        except Exception as e:print('no answer',s,repr(e)[:80],flush=True)
    with ThreadPoolExecutor(8) as T:list(T.map(quiet,want))
    def album(i):
        if i not in F:F[i]=pan(i)
        return F[i]
    for d,i,j in R:
        if any(np.hypot(*(E[j]-E[o['new']]))<60 for o in out) or not album(i) or not album(j):continue
        c=[]
        for k in np.argsort(D[j]):
            k=int(k)
            if D[j,k]>=100 and sol[k]<sol[j] and D[i,k]>=100 and all(D[k,q]>=100 for q in c) and album(k):c.append(k)
            if len(c)==10:break
        if len(c)<10:continue
        out.append(dict(old=i,new=j,sols=[int(sol[i]),int(sol[j])],distance=round(float(D[i,j]),1),others=c,other_distance=[round(float(D[j,k])) for k in c]));print(len(out),out[-1]['sols'],out[-1]['distance'],out[-1]['other_distance'],flush=True)
    (H/'pairs.json').write_text(json.dumps(out,indent=0));use=sorted({q for o in out for q in (o['old'],o['new'],*o['others'])});(H/'frames.json').write_text(json.dumps({str(q):F[q] for q in use}));print(len(out),'returns kept',len(use),'panoramas',sum(len(F[q]) for q in use),'photographs')
