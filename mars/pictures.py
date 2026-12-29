"""Photographs of frames.json as 512 pixel gray pictures.   python pictures.py OUT"""
import json,sys,io,time,urllib.request
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
H=Path(__file__).resolve().parent;O=Path(sys.argv[1]);O.mkdir(parents=True,exist_ok=True)
def one(x):
    f=O/f'{x[0]}.jpg'
    if f.exists():return 1
    for _ in range(4):
        try:
            u=x[1].replace('http://','https://').replace('mars.jpl.nasa.gov','mars.nasa.gov');b=urllib.request.urlopen(urllib.request.Request(u,headers={'User-Agent':'Mozilla/5.0'}),timeout=60).read();Image.open(io.BytesIO(b)).convert('L').resize((512,512),Image.LANCZOS).save(f,quality=92);return 1
        except Exception as e:time.sleep(2);err=repr(e)
    print('failed',x[0],err[:100],flush=True);return 0
L=[x for v in json.loads((H/'frames.json').read_text()).values() for x in v]
with ThreadPoolExecutor(12) as T:print(sum(T.map(one,L)),'of',len(L))
