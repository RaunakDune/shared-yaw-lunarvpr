"""Pictures of the POLAR Traverse dataset of NASA Ames (Hansen and others 2024), taken out of the zips one by one.   python trav_get.py
For every view, traverse, position and camera the exposure whose bright parts come closest to 0.7 of the range, as in lab_get.py. The brightness at 100 ms says which exposure to try first. Nothing is shown or scored. Writes trav/pic/{view}{traverse}_{position}_{camera}.png and trav/log.json"""
import json,re,zlib,struct,urllib.request,numpy as np,cv2,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
D=json.load(open('trav/list.json'));P=Path('trav/pic');P.mkdir(exist_ok=True);log={}
def get(v,e,tries=6):
    n,o,k,s,t=e;u=f'https://ti.arc.nasa.gov/dataset/PolarTrav/downloads/View{v}.zip'
    for i in range(tries):
        try:
            b=urllib.request.urlopen(urllib.request.Request(u,headers={'Range':f'bytes={o}-{o+k+400}'}),timeout=90).read();a,c=struct.unpack('<HH',b[26:30]);q=b[30+a+c:30+a+c+k];q=zlib.decompress(q,-15) if t==8 else q;assert len(q)==s;return q
        except Exception as x:
            if i==tries-1:raise
            time.sleep(3*(i+1))
def bright(x):h,w=x.shape;return float(np.percentile(x[h*3//10:h*8//10,w//5:w*4//5],95))/(65535. if x.dtype==np.uint16 else 255.)
def one(k):
    if (P/f'{k}.png').exists():return
    v,E=int(k[0]),G[k];ms=100;seen={}
    for _ in range(4):
        b=get(v,E[ms]);x=cv2.imdecode(np.frombuffer(b,'uint8'),cv2.IMREAD_UNCHANGED);x=x if x.ndim==2 else x[...,0];q=bright(x);seen[ms]=(q,b,x.shape,str(x.dtype));want=ms*.7/max(q,.002) if q<.97 else ms/6;m=min(E,key=lambda a:abs(np.log(a/want)))
        if m in seen:break
        ms=m
    ms=min(seen,key=lambda a:abs(np.log(max(seen[a][0],1e-4)/.7)) if seen[a][0]<.97 else 9.);(P/f'{k}.png').write_bytes(seen[ms][1]);log[k]=(ms,round(seen[ms][0],3),*seen[ms][2:],len(seen))
G={}
for v,a in D.items():
    for e in a:
        m=re.match(r'View(\d)/Traverse(\d)/(\d+)m/loc\d+_cam([LR])_(\d+)ms\.png$',e[0])
        if m:G.setdefault(f'{m[1]}{m[2]}_{m[3]}_{m[4]}',{})[int(m[5])]=e
        elif e[0].endswith(('.txt','.yml','.csv')):f=Path('trav/meta')/f'{v}_{e[0].replace("/","_")}';f.parent.mkdir(exist_ok=True);f.exists() or f.write_bytes(get(int(v),e))
print(len(G),flush=True);t0=time.time()
with ThreadPoolExecutor(6) as ex:
    for i,_ in enumerate(ex.map(one,sorted(G))):
        if i%22==21:print(i+1,round(time.time()-t0),flush=True);json.dump(log,open('trav/log.json','w'))
json.dump(log,open('trav/log.json','w'));print('done')
